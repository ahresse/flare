"""Core FFmpeg and GStreamer VA-API encoding engine."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

CODEC_TO_FFMPEG = {
    "h264": "h264_vaapi",
    "hevc": "hevc_vaapi",
    "av1": "av1_vaapi",
}

# Uses the modern GStreamer VA plugin (gstreamer1.0-plugins-bad).
# vaapih264enc / vaapih265enc (gstreamer1.0-vaapi) are legacy; they do not
# support AV1. vah264enc / vah265enc / vav1enc work uniformly for all codecs.
CODEC_TO_GSTREAMER = {
    "h264": "vah264enc",
    "hevc": "vah265enc",
    "av1": "vav1enc",
}

CODEC_TO_GSTREAMER_PARSER = {
    "h264": "h264parse",
    "hevc": "h265parse",
    "av1": "av1parse",
}

# av1parse has no config-interval property; h264parse and h265parse do.
CODEC_TO_GSTREAMER_PARSER_PROPS = {
    "h264": "config-interval=-1",
    "hevc": "config-interval=-1",
    "av1": "",
}

HARDWARE_FAILURE_PATTERNS = (
    "no va display found",
    "failed to initialise vaapi connection",
    "failed to initialize vaapi connection",
    "vainitialize failed",
    "could not open drm render node",
)

QUALITY_PATTERNS = {
    "psnr": re.compile(r"average:(?P<value>[0-9.]+)"),
    "ssim": re.compile(r"All:(?P<value>[0-9.]+)"),
}

# ffprobe output pattern: "bit_rate=<value>" (bits/s)
_BITRATE_PATTERN = re.compile(r"bit_rate=(?P<value>[0-9]+)")

Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(slots=True)
class EncodeRequest:
    """All parameters that describe a single encode job."""

    backend: str
    codec: str
    input_path: str | None
    output_path: str
    vaapi_device: str = "/dev/dri/renderD128"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    bitrate: str = "6M"
    reference_path: str | None = None
    num_buffers: int = 300
    test_pattern: str = "smpte"

    def normalized_codec(self) -> str:
        """Return the lower-case codec name, raising ValueError if unsupported."""
        codec = self.codec.lower()
        if codec not in CODEC_TO_FFMPEG:
            raise ValueError(f"Unsupported codec: {self.codec}")
        return codec


@dataclass(slots=True)
class QualityMetrics:
    """PSNR and SSIM values computed from a reference comparison."""

    psnr: float | None
    ssim: float | None
    raw_output: str


@dataclass(slots=True)
class ExecutionResult:
    """Outcome of a single encode invocation."""

    backend: str
    codec: str
    command: Sequence[str] | str
    returncode: int
    stdout: str
    stderr: str
    encoder_available: bool
    metrics: QualityMetrics | None = None
    actual_bitrate_kbps: int | None = None


class FFmpegEngine:
    """Builds and parses FFmpeg VA-API encode commands."""

    def build_command(self, request: EncodeRequest) -> list[str]:
        """Return the ffmpeg command list for *request*."""
        codec = request.normalized_codec()
        if not request.input_path:
            raise ValueError("FFmpeg backend requires an input path")
        # Input files (Y4M, MP4, …) carry their own headers; do not override
        # with -f rawvideo or the encoder will receive scrambled pixel data.
        return [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-vaapi_device",
            request.vaapi_device,
            "-i",
            request.input_path,
            "-vf",
            "format=nv12,hwupload",
            "-c:v",
            CODEC_TO_FFMPEG[codec],
            "-b:v",
            request.bitrate,
            request.output_path,
        ]

    def parse_result(
        self,
        request: EncodeRequest,
        completed: subprocess.CompletedProcess[str],
        command: Sequence[str],
    ) -> ExecutionResult:
        """Convert a CompletedProcess into an ExecutionResult for FFmpeg."""
        combined = f"{completed.stdout}\n{completed.stderr}".lower()
        available = completed.returncode == 0 and not any(
            pattern in combined for pattern in HARDWARE_FAILURE_PATTERNS
        )
        return ExecutionResult(
            backend="ffmpeg",
            codec=request.normalized_codec(),
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            encoder_available=available,
        )


class GStreamerEngine:
    """Builds and parses GStreamer VA-API encode pipelines."""

    def build_parse_launch_pipeline(self, request: EncodeRequest) -> str:
        """Return a gst-launch-1.0 pipeline string for *request*."""
        codec = request.normalized_codec()
        parser = CODEC_TO_GSTREAMER_PARSER[codec]
        parser_props = CODEC_TO_GSTREAMER_PARSER_PROPS[codec]
        parser_segment = f"{parser} {parser_props}".strip()
        output_path = shlex.quote(request.output_path)
        if request.input_path:
            # Resolution and framerate come from the file itself; applying
            # hardcoded caps here causes not-negotiated errors when the file
            # resolution differs from the EncodeRequest defaults.
            caps = "video/x-raw,format=NV12"
            source = (
                f"filesrc location={shlex.quote(request.input_path)} "
                "! y4mdec ! videoconvert"
            )
        else:
            caps = (
                f"video/x-raw,format=NV12,width={request.width},height={request.height},"
                f"framerate={request.fps}/1"
            )
            source = (
                f"videotestsrc pattern={request.test_pattern} "
                f"num-buffers={request.num_buffers} is-live=false ! videoconvert"
            )
        return (
            f"{source} ! {caps} "
            f"! {CODEC_TO_GSTREAMER[codec]} device-path={request.vaapi_device} "
            f"bitrate={self._bitrate_kbps(request.bitrate)} "
            f"! {parser_segment} ! mp4mux ! filesink location={output_path}"
        )

    def build_command(self, request: EncodeRequest) -> list[str]:
        """Return the gst-launch-1.0 command list for *request*."""
        pipeline = self.build_parse_launch_pipeline(request)
        return ["gst-launch-1.0", "-e", *shlex.split(pipeline)]

    def parse_result(
        self,
        request: EncodeRequest,
        completed: subprocess.CompletedProcess[str],
        command: Sequence[str],
    ) -> ExecutionResult:
        """Convert a CompletedProcess into an ExecutionResult for GStreamer."""
        combined = f"{completed.stdout}\n{completed.stderr}".lower()
        available = completed.returncode == 0 and not any(
            pattern in combined for pattern in HARDWARE_FAILURE_PATTERNS
        )
        return ExecutionResult(
            backend="gstreamer",
            codec=request.normalized_codec(),
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            encoder_available=available,
        )

    @staticmethod
    def _bitrate_kbps(bitrate: str) -> int:
        units = {"K": 1, "M": 1000, "G": 1_000_000}
        suffix = bitrate[-1].upper()
        if suffix.isdigit():
            return int(bitrate)
        return int(float(bitrate[:-1]) * units[suffix])


class QualityMetricsRunner:
    """Runs FFmpeg lavfi PSNR/SSIM comparisons and parses the output."""

    def build_command(self, reference_path: str, distorted_path: str) -> list[str]:
        """Return the ffmpeg command that computes PSNR and SSIM metrics."""
        return [
            "ffmpeg",
            "-hide_banner",
            "-i",
            reference_path,
            "-i",
            distorted_path,
            "-lavfi",
            "[0:v][1:v]psnr=stats_file=-;[0:v][1:v]ssim=stats_file=-",
            "-f",
            "null",
            "-",
        ]

    def parse_output(self, stderr: str) -> QualityMetrics:
        """Extract PSNR and SSIM values from ffmpeg lavfi stderr output."""
        psnr_match = QUALITY_PATTERNS["psnr"].search(stderr)
        ssim_match = QUALITY_PATTERNS["ssim"].search(stderr)
        return QualityMetrics(
            psnr=float(psnr_match.group("value")) if psnr_match else None,
            ssim=float(ssim_match.group("value")) if ssim_match else None,
            raw_output=stderr,
        )


class BitrateProbe:
    """Measures the actual bitrate of an encoded file using ffprobe."""

    def build_command(self, path: str) -> list[str]:
        """Return the ffprobe command that reports the video stream bit_rate."""
        return [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=bit_rate",
            "-of", "default=noprint_wrappers=1",
            path,
        ]

    def parse_output(self, stdout: str) -> int | None:
        """Extract bit_rate (kbps) from ffprobe output; return None on failure."""
        m = _BITRATE_PATTERN.search(stdout)
        if m:
            return int(m.group("value")) // 1000
        return None


class FlareEngine:
    """Top-level engine that delegates to FFmpegEngine or GStreamerEngine."""

    def __init__(self, backend: str) -> None:
        normalized = backend.lower()
        if normalized == "ffmpeg":
            self.backend = FFmpegEngine()
        elif normalized == "gstreamer":
            self.backend = GStreamerEngine()
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend_name = normalized
        self.metrics = QualityMetricsRunner()
        self.bitrate_probe = BitrateProbe()

    def build(self, request: EncodeRequest) -> Sequence[str] | str:
        """Build and return the encode command without executing it."""
        self._validate_backend(request)
        return self.backend.build_command(request)

    def run(self, request: EncodeRequest, runner: Runner | None = None) -> ExecutionResult:
        """Execute the encode and optionally compute quality metrics."""
        self._validate_backend(request)
        runner = runner or subprocess.run
        command = self.build(request)
        completed = runner(command, capture_output=True, text=True, check=False)
        result = self.backend.parse_result(request, completed, command)
        if result.returncode == 0 and request.reference_path:
            metrics_command = self.metrics.build_command(
                request.reference_path, request.output_path
            )
            metrics_completed = runner(metrics_command, capture_output=True, text=True, check=False)
            result.metrics = self.metrics.parse_output(metrics_completed.stderr)
        if result.returncode == 0:
            probe_cmd = self.bitrate_probe.build_command(request.output_path)
            probe_completed = runner(probe_cmd, capture_output=True, text=True, check=False)
            result.actual_bitrate_kbps = self.bitrate_probe.parse_output(probe_completed.stdout)
        return result

    def gst_parse_launch(self, request: EncodeRequest) -> str:
        """Return the GStreamer parse-launch pipeline string for *request*."""
        if self.backend_name != "gstreamer":
            raise ValueError("Gst.parse_launch is only available for the gstreamer backend")
        return self.backend.build_parse_launch_pipeline(request)

    @staticmethod
    def _validate_backend(request: EncodeRequest) -> None:
        """Raise ValueError if request.backend is not a supported value."""
        if request.backend.lower() not in {"ffmpeg", "gstreamer"}:
            raise ValueError(f"Unsupported backend: {request.backend}")


def request_from_paths(
    backend: str,
    codec: str,
    input_path: str | None,
    output_path: str,
    device: str = "/dev/dri/renderD128",
    reference_path: str | None = None,
    num_buffers: int = 300,
    test_pattern: str = "smpte",
) -> EncodeRequest:
    """Convenience constructor that resolves string paths to Path objects."""
    return EncodeRequest(
        backend=backend,
        codec=codec,
        input_path=str(Path(input_path)) if input_path else None,
        output_path=str(Path(output_path)),
        vaapi_device=device,
        reference_path=str(Path(reference_path)) if reference_path else None,
        num_buffers=num_buffers,
        test_pattern=test_pattern,
    )
