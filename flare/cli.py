"""CLI entry-point for the Flare encoder validation framework."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .engine import FlareEngine, GStreamerEngine, request_from_paths
from .gpu import GpuMonitor

# ---------------------------------------------------------------------------
# Test-suite sub-command helpers
# ---------------------------------------------------------------------------

_SUITES = {
    "pipeline": "TestPipelineBuilder",
    "config": "TestEncodeRequestConfig",
    "availability": "TestEncoderAvailabilityDetection",
    "metrics": "TestQualityMetrics",
    "validation": "TestValidationGuards",
    "fetch": "TestFetchCommand",
    "gpu": "TestGpuMonitor",
    "bitrate": "TestBitrateProbe",
}

_SUITE_DESCRIPTIONS: dict[str, str] = {
    "TestPipelineBuilder": (
        "Validates that every codec × backend combination produces the correct "
        "encoder element, wrapper flags, videotestsrc source, and structural "
        "pipeline tokens (e.g. h264parse config-interval, av1parse quirks)."
    ),
    "TestEncodeRequestConfig": (
        "Validates that non-default request fields — resolution, FPS, device path, "
        "bitrate unit conversion (K/M/G), num-buffers, test-pattern — are faithfully "
        "propagated into the generated command or pipeline caps string."
    ),
    "TestEncoderAvailabilityDetection": (
        "Validates that every HARDWARE_FAILURE_PATTERNS entry is recognised across "
        "both backends (parametrized), success logs are not false-positived, "
        "non-zero exit without a known pattern is treated as unavailable, and the "
        "/dev/dri path regression is covered."
    ),
    "TestQualityMetrics": (
        "Validates PSNR and SSIM parsing from FFmpeg lavfi output, edge-cases "
        "(missing one or both values), raw-output preservation, lavfi command "
        "structure, and the trigger conditions (success + reference path required)."
    ),
    "TestValidationGuards": (
        "Validates that unsupported backends and codecs, missing FFmpeg input path, "
        "gst_parse_launch called on the FFmpeg engine, and request/engine backend "
        "mismatch are all rejected eagerly with descriptive errors."
    ),
    "TestFetchCommand": (
        "Validates the clip catalog contents, direct urllib download helper, "
        "FFmpeg-based transcoding download, skip-if-cached behaviour, "
        "failure handling, and the clip listing function."
    ),
    "TestGpuMonitor": (
        "Validates GpuMonitor sysfs path detection, background-thread polling, "
        "busy-percentage and frequency calculation, unavailable fallback, "
        "and that stats() returns correct averages and peaks."
    ),
    "TestBitrateProbe": (
        "Validates BitrateProbe command construction, ffprobe output parsing, "
        "bit_rate unit conversion (bits/s to kbps), missing/zero value handling, "
        "and that actual_bitrate_kbps is populated on the ExecutionResult."
    ),
}


_PYTEST_ARGS = [
    "-v", "--tb=short", "--no-header", "--color=no", "--override-ini=addopts=",
]


def _parse_counts(output: str) -> tuple[int, int, int]:
    """Return (passed, failed, error) from a pytest summary line."""
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    error = int(m.group(1)) if (m := re.search(r"(\d+) error", output)) else 0
    return passed, failed, error


def _run_suite(suite_class: str, tests_dir: Path) -> dict:
    """Run a single pytest class silently and return a result dict."""
    node = f"{tests_dir / 'test_engine.py'}::{suite_class}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", node, *_PYTEST_ARGS],
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    passed, failed, error = _parse_counts(output)
    return {
        "class": suite_class,
        "passed": passed,
        "failed": failed,
        "error": error,
        "ok": proc.returncode == 0,
        "output": output,
    }


def _run_suite_streaming(suite_class: str, tests_dir: Path) -> dict:
    """Run a single pytest class, printing each test result live."""
    node = f"{tests_dir / 'test_engine.py'}::{suite_class}"
    with subprocess.Popen(
        [sys.executable, "-m", "pytest", node, *_PYTEST_ARGS],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        lines: list[str] = []
        failure_block: list[str] = []
        in_failure = False
        for line in proc.stdout:  # type: ignore[union-attr]
            lines.append(line)
            # Individual test result lines: "...::test_name[param] PASSED   [ 6%]"
            m = re.search(r"::(test_\w+(?:\[[^\]]+\])?)\s+(PASSED|FAILED|ERROR)", line)
            if m:
                name, status = m.group(1), m.group(2)
                symbol = "✓" if status == "PASSED" else "✗"
                label = f"    {symbol} {name}"
                if status != "PASSED":
                    label += f"  [{status}]"
                print(label)
                in_failure = False
            # Capture failure detail blocks (everything between FAILED header and summary)
            elif re.search(r"^(FAILED|ERROR) ", line):
                in_failure = True
                failure_block.append(line)
            elif in_failure and re.search(r"=====.*=====|\d+ (passed|failed)", line):
                in_failure = False
            elif in_failure:
                failure_block.append(line)
            # Print the final summary line
            elif re.search(r"\d+ (passed|failed|error)", line):
                print(f"  → {line.strip()}")
        proc.wait()
    if failure_block:
        print()
        print(textwrap.indent("".join(failure_block).strip(), "    | "))
    output = "".join(lines)
    passed, failed, error = _parse_counts(output)
    return {
        "class": suite_class,
        "passed": passed,
        "failed": failed,
        "error": error,
        "ok": proc.returncode == 0,
        "output": output,
    }


def _print_suite_results(results: list[dict], *, verbose: bool) -> None:
    col_name = max(len(r["class"]) for r in results)
    header = f"  {'Suite':<{col_name}}  {'Passed':>6}  {'Failed':>6}  {'Status'}"
    print()
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        print(
            f"  {r['class']:<{col_name}}  {r['passed']:>6}  {r['failed']:>6}  {status}"
        )
        if verbose and not r["ok"]:
            print(textwrap.indent(r["output"].strip(), "    | "))
    print()
    total_p = sum(r["passed"] for r in results)
    total_f = sum(r["failed"] for r in results)
    total_e = sum(r["error"] for r in results)
    overall = "ALL PASSED" if all(r["ok"] for r in results) else "FAILURES DETECTED"
    print(f"  Total: {total_p} passed, {total_f} failed, {total_e} errors — {overall}")
    print()


def _print_suite_header(suite_class: str) -> None:
    desc = _SUITE_DESCRIPTIONS[suite_class]
    width = 72
    print()
    print(f"  ┌─ {suite_class}")
    for chunk in textwrap.wrap(desc, width - 5):
        print(f"  │  {chunk}")
    print(f"  └{'─' * (width - 3)}")


def cmd_test(args: argparse.Namespace) -> int:
    """Run one or more test suites and report the results."""
    tests_dir = Path(__file__).parent.parent / "tests"
    suites = list(_SUITES.values()) if args.suite == "all" else [_SUITES[args.suite]]
    results = []
    for suite_class in suites:
        if args.verbose:
            _print_suite_header(suite_class)
            r = _run_suite_streaming(suite_class, tests_dir)
        else:
            print(f"  Running {suite_class} …", end="", flush=True)
            r = _run_suite(suite_class, tests_dir)
            print(f"  {'OK' if r['ok'] else 'FAILED'}")
        results.append(r)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        _print_suite_results(results, verbose=args.verbose)

    return 0 if all(r["ok"] for r in results) else 1


# ---------------------------------------------------------------------------
# Encode sub-command
# ---------------------------------------------------------------------------


def cmd_encode(args: argparse.Namespace) -> int:
    """Run a single encode job and display encoder status, metrics, and GPU load."""
    if args.backend == "ffmpeg" and not args.input:
        raise SystemExit("--input is required when --backend=ffmpeg")
    if not Path(args.device).exists():
        raise SystemExit(
            f"VAAPI device not found: {args.device}\n"
            "  Ensure the Intel GPU driver (intel-media-va-driver) is loaded "
            "and the render node is accessible."
        )

    request = request_from_paths(
        backend=args.backend,
        codec=args.codec,
        input_path=args.input,
        output_path=args.output,
        device=args.device,
        reference_path=args.reference,
        num_buffers=args.num_buffers,
        test_pattern=args.test_pattern,
    )
    engine = FlareEngine(args.backend)
    if args.dry_run:
        if args.backend == "gstreamer":
            command = engine.gst_parse_launch(request)
        else:
            command = engine.build(request)
        print(json.dumps({"backend": args.backend, "command": command}, indent=2))
        return 0

    _probe = GpuMonitor()
    baseline_gpu = None
    cooldown_gpu = None
    if _probe.available:
        print("  Measuring GPU baseline (5 s)...", flush=True)
        baseline_gpu = GpuMonitor.measure(5.0)

    with GpuMonitor() as monitor:
        result = engine.run(request)
    enc_gpu = monitor.stats()

    if baseline_gpu is not None:
        print("  Measuring GPU cooldown (5 s)...", flush=True)
        cooldown_gpu = GpuMonitor.measure(5.0)

    enc_status = "available" if result.encoder_available else "NOT available"
    print()
    print(f"  Backend  : {result.backend}")
    print(f"  Codec    : {result.codec.upper()}")
    print(f"  Encoder  : {enc_status}")
    print(f"  Output   : {args.output}")

    if not result.encoder_available:
        combined = f"{result.stdout}\n{result.stderr}".strip()
        if combined:
            print()
            print("  Error output:")
            for line in combined.splitlines():
                if line.strip():
                    print(f"    {line}")
        print()
        return 1

    if result.metrics:
        print()
        psnr = result.metrics.psnr
        ssim = result.metrics.ssim
        psnr_str = f"{psnr:.2f} dB" if psnr is not None else "n/a"
        ssim_str = f"{ssim:.4f}" if ssim is not None else "n/a"

        # Rough quality thresholds (PSNR ≥ 40 dB / SSIM ≥ 0.99 → excellent)
        def _psnr_label(v: float | None) -> str:
            if v is None:
                return ""
            if v >= 45:
                return "  (excellent)"
            if v >= 40:
                return "  (good)"
            if v >= 35:
                return "  (acceptable)"
            return "  (poor)"

        def _ssim_label(v: float | None) -> str:
            if v is None:
                return ""
            if v >= 0.99:
                return "  (excellent)"
            if v >= 0.95:
                return "  (good)"
            if v >= 0.90:
                return "  (acceptable)"
            return "  (poor)"

        print(f"  PSNR     : {psnr_str}{_psnr_label(psnr)}")
        print(f"  SSIM     : {ssim_str}{_ssim_label(ssim)}")
    elif args.reference:
        print()
        print("  Metrics  : unavailable (encode did not succeed)")

    if result.actual_bitrate_kbps is not None:
        target_kbps = GStreamerEngine._bitrate_kbps(request.bitrate)
        actual_kbps = result.actual_bitrate_kbps
        deviation_pct = (actual_kbps - target_kbps) / target_kbps * 100 if target_kbps else 0
        sign = "+" if deviation_pct >= 0 else ""
        label = f"  ({sign}{deviation_pct:.1f}% vs {request.bitrate} target)"
        print()
        print(f"  Bitrate  : {actual_kbps:,} kbps{label}")

    if enc_gpu.available and enc_gpu.samples > 0:
        print()

        def _fmt_busy(s) -> str:
            if s is None or s.samples == 0:
                return "n/a"
            return (
                f"{s.busy_pct_avg:.1f}% avg / {s.busy_pct_peak:.1f}% peak"
                f"  ({s.samples} samples)"
            )

        if baseline_gpu is not None:
            print(f"  GPU baseline : {_fmt_busy(baseline_gpu)}")
        print(f"  GPU encode   : {_fmt_busy(enc_gpu)}")
        if cooldown_gpu is not None:
            print(f"  GPU cooldown : {_fmt_busy(cooldown_gpu)}")
        f_avg = f"{int(enc_gpu.freq_mhz_avg)} MHz" if enc_gpu.freq_mhz_avg is not None else "n/a"
        f_peak = f"{int(enc_gpu.freq_mhz_peak)} MHz" if enc_gpu.freq_mhz_peak is not None else "n/a"
        print(f"  GPU freq enc : {f_avg} avg / {f_peak} peak")

    print()
    return result.returncode


# ---------------------------------------------------------------------------
# Fetch sub-command
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Clip:
    url: str
    description: str
    size_hint: str
    via_ffmpeg: bool = False
    ffmpeg_extra: tuple[str, ...] = ()


_CLIP_CATALOG: dict[str, _Clip] = {
    "akiyo": _Clip(
        url="https://media.xiph.org/video/derf/y4m/akiyo_cif.y4m",
        description="Akiyo talking head, CIF 352×288, 300 frames (10 s @ 30 fps)",
        size_hint="~2.5 MB",
    ),
    "foreman": _Clip(
        url="https://media.xiph.org/video/derf/y4m/foreman_cif.y4m",
        description="Foreman outdoor scene, CIF 352×288, 300 frames (10 s @ 30 fps)",
        size_hint="~10 MB",
    ),
    "bbb": _Clip(
        url=(
            "https://commondatastorage.googleapis.com"
            "/gtv-videos-bucket/sample/BigBuckBunny.mp4"
        ),
        description="Big Buck Bunny, first 15 s @ 720p, streamed and transcoded via FFmpeg",
        size_hint="streamed",
        via_ffmpeg=True,
        ffmpeg_extra=("-t", "15", "-vf", "scale=1280:720", "-pix_fmt", "yuv420p"),
    ),
}


def _list_clips() -> None:
    col = max(len(k) for k in _CLIP_CATALOG)
    print()
    print(f"  {'Name':<{col}}  {'Size':>10}  Description")
    print(f"  {'-' * col}  {'-' * 10}  {'-' * 55}")
    for name, clip in _CLIP_CATALOG.items():
        note = "  (needs FFmpeg)" if clip.via_ffmpeg else ""
        print(f"  {name:<{col}}  {clip.size_hint:>10}  {clip.description}{note}")
    print()
    print("  Download with: flare fetch --clip <name>")
    print()


def _download_direct(url: str, dest: Path) -> None:
    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100, block_num * block_size * 100 // total_size)
            mb = total_size / 1_048_576
            print(f"\r  {pct:3d}%  ({mb:.1f} MB total)", end="", flush=True)
        else:
            downloaded = block_num * block_size / 1_048_576
            print(f"\r  {downloaded:.1f} MB …", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def _download_ffmpeg(url: str, dest: Path, extra_args: list[str]) -> None:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", url, *extra_args, str(dest), "-y",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg transcoding failed:\n{proc.stderr}")


def cmd_fetch(args: argparse.Namespace) -> int:
    """Download a reference clip from the catalog to the local cache."""
    if args.list or not args.clip:
        _list_clips()
        return 0

    clip = _CLIP_CATALOG[args.clip]
    cache_dir = Path(args.cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{args.clip}.y4m"

    if dest.exists() and not args.force:
        print(f"  Already downloaded: {dest}")
        print("  Pass --force to re-download.")
    else:
        print(f"  Clip     : {args.clip}")
        print(f"  {clip.description}  ({clip.size_hint})")
        print()
        if clip.via_ffmpeg:
            print("  Streaming and transcoding via FFmpeg …")
            _download_ffmpeg(clip.url, dest, list(clip.ffmpeg_extra))
        else:
            print(f"  Source   : {clip.url}")
            print("  Downloading …")
            _download_direct(clip.url, dest)
        mb = dest.stat().st_size / 1_048_576
        print(f"  Saved to : {dest}  ({mb:.1f} MB)")

    print()
    for backend in ("gstreamer", "ffmpeg"):
        label = "GStreamer" if backend == "gstreamer" else "FFmpeg   "
        cmd_hint = (
            f"flare encode --backend {backend} --codec h264"
            f" --input {dest} --output out.mp4"
        )
        print(f"  {label}: {cmd_hint}")
    print()
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    parser = argparse.ArgumentParser(
        description="Validate Intel VA-API and QuickSync encoder paths",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # -- encode ---------------------------------------------------------------
    enc = sub.add_parser("encode", help="Run or dry-run a hardware encode")
    enc.add_argument("--backend", choices=["ffmpeg", "gstreamer"], required=True)
    enc.add_argument("--codec", choices=["h264", "hevc", "av1"], required=True)
    enc.add_argument("--input", metavar="FILE",
                     help="Input file (required for --backend=ffmpeg)")
    enc.add_argument("--output", required=True, metavar="FILE")
    enc.add_argument("--device", default="/dev/dri/renderD128", metavar="PATH")
    enc.add_argument("--reference", metavar="FILE",
                     help="Reference file for PSNR/SSIM comparison")
    enc.add_argument("--num-buffers", type=int, default=300, metavar="N",
                     help="GStreamer videotestsrc buffer count (default: 300)")
    enc.add_argument("--test-pattern", default="smpte", metavar="NAME",
                     help="videotestsrc pattern (default: smpte)")
    enc.add_argument("--dry-run", action="store_true",
                     help="Print the pipeline/command without running it")
    enc.set_defaults(func=cmd_encode)

    # -- test -----------------------------------------------------------------
    tst = sub.add_parser("test", help="Run encoder validation test suites")
    tst.add_argument(
        "--suite",
        choices=["all", *_SUITES],
        default="all",
        help="Test suite to run (default: all)",
    )
    tst.add_argument(
        "--verbose", "-v", action="store_true",
        help=(
            "Show suite description, each test name as it runs, "
            "and failure details inline"
        ),
    )
    tst.add_argument("--json", action="store_true",
                     help="Emit results as JSON instead of a table")
    tst.set_defaults(func=cmd_test)

    # -- fetch ----------------------------------------------------------------
    fch = sub.add_parser("fetch", help="Download a test video clip to the local cache")
    fch.add_argument(
        "--clip",
        choices=[*_CLIP_CATALOG],
        metavar="NAME",
        help="Clip to download (omit to list all available clips)",
    )
    fch.add_argument(
        "--list", "-l", action="store_true",
        help="List available clips and exit",
    )
    fch.add_argument(
        "--cache-dir",
        default="~/.cache/flare",
        metavar="PATH",
        help="Download directory (default: ~/.cache/flare)",
    )
    fch.add_argument(
        "--force", action="store_true",
        help="Re-download even if the clip is already cached",
    )
    fch.set_defaults(func=cmd_fetch)

    return parser


def main() -> int:
    """Parse CLI arguments and dispatch to the appropriate sub-command."""
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
