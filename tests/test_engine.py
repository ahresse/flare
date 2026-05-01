"""Unit tests for all Flare engine, CLI, and GPU monitor components."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import pytest

from flare.engine import (
    CODEC_TO_FFMPEG,
    CODEC_TO_GSTREAMER,
    HARDWARE_FAILURE_PATTERNS,
    BitrateProbe,
    EncodeRequest,
    FlareEngine,
    GStreamerEngine,
    QualityMetricsRunner,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

ALL_CODECS = ["h264", "hevc", "av1"]


def _gst_request(tmp_path, codec: str = "h264") -> EncodeRequest:
    return EncodeRequest(
        backend="gstreamer",
        codec=codec,
        input_path=None,
        output_path=str(tmp_path / "output.mp4"),
    )


def _ffmpeg_request(tmp_path, codec: str = "h264") -> EncodeRequest:
    return EncodeRequest(
        backend="ffmpeg",
        codec=codec,
        input_path=str(tmp_path / "input.y4m"),
        output_path=str(tmp_path / "output.mp4"),
    )


def _ok_runner(stderr: str = ""):
    def _run(command, **_kwargs):
        return subprocess.CompletedProcess(
            args=command, returncode=0, stdout="", stderr=stderr
        )

    return _run


def _err_runner(stderr: str = "", returncode: int = 1):
    def _run(command, **_kwargs):
        return subprocess.CompletedProcess(
            args=command, returncode=returncode, stdout="", stderr=stderr
        )

    return _run


# ---------------------------------------------------------------------------
# Suite 1 – Pipeline builder
# Validates that every codec × backend combination produces the correct
# encoder element, wrapper flags, and structural pipeline tokens.
# ---------------------------------------------------------------------------


class TestPipelineBuilder:
    @pytest.mark.parametrize("codec", ALL_CODECS)
    def test_ffmpeg_uses_vaapi_encoder_for_codec(self, tmp_path, codec):
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path, codec))

        assert CODEC_TO_FFMPEG[codec] in command
        assert "-vaapi_device" in command

    @pytest.mark.parametrize("codec", ALL_CODECS)
    def test_gstreamer_uses_va_encoder_for_codec(self, tmp_path, codec):
        pipeline = FlareEngine("gstreamer").gst_parse_launch(_gst_request(tmp_path, codec))

        assert CODEC_TO_GSTREAMER[codec] in pipeline

    @pytest.mark.parametrize("codec", ALL_CODECS)
    def test_gstreamer_command_begins_with_gst_launch(self, tmp_path, codec):
        command = GStreamerEngine().build_command(_gst_request(tmp_path, codec))

        assert command[0] == "gst-launch-1.0"
        assert "-e" in command

    def test_gstreamer_uses_videotestsrc_not_filesrc(self, tmp_path):
        pipeline = FlareEngine("gstreamer").gst_parse_launch(_gst_request(tmp_path))

        assert "videotestsrc" in pipeline
        assert "filesrc" not in pipeline

    def test_ffmpeg_command_starts_with_standard_flags(self, tmp_path):
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path))

        assert command[:5] == [
            "ffmpeg", "-hide_banner", "-y", "-vaapi_device", "/dev/dri/renderD128"
        ]

    def test_ffmpeg_output_path_is_last_argument(self, tmp_path):
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path))

        assert command[-1] == str(tmp_path / "output.mp4")

    def test_gstreamer_pipeline_contains_output_path(self, tmp_path):
        pipeline = FlareEngine("gstreamer").gst_parse_launch(_gst_request(tmp_path))

        assert "filesink location=" in pipeline
        assert "output.mp4" in pipeline

    @pytest.mark.parametrize("codec", ["h264", "hevc"])
    def test_gstreamer_h264_hevc_have_config_interval(self, tmp_path, codec):
        pipeline = FlareEngine("gstreamer").gst_parse_launch(_gst_request(tmp_path, codec))

        assert "config-interval=-1" in pipeline

    def test_gstreamer_av1_omits_config_interval(self, tmp_path):
        pipeline = FlareEngine("gstreamer").gst_parse_launch(_gst_request(tmp_path, "av1"))

        assert "av1parse" in pipeline
        assert "config-interval" not in pipeline

    def test_gstreamer_uses_filesrc_when_input_path_provided(self, tmp_path):
        input_path = str(tmp_path / "input.y4m")
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=input_path,
            output_path=str(tmp_path / "out.mp4"),
        )
        pipeline = FlareEngine("gstreamer").gst_parse_launch(req)

        assert "filesrc" in pipeline
        assert "y4mdec" in pipeline
        assert "videotestsrc" not in pipeline
        assert "input.y4m" in pipeline

    def test_gstreamer_filesrc_pipeline_still_contains_encoder(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="hevc",
            input_path=str(tmp_path / "input.y4m"),
            output_path=str(tmp_path / "out.mp4"),
        )
        pipeline = FlareEngine("gstreamer").gst_parse_launch(req)

        assert CODEC_TO_GSTREAMER["hevc"] in pipeline
        assert "filesink location=" in pipeline
        assert "config-interval=-1" in pipeline


# ---------------------------------------------------------------------------
# Suite 2 – Encode request configuration
# Validates that non-default request fields are faithfully propagated into
# the generated command or pipeline string.
# ---------------------------------------------------------------------------


class TestEncodeRequestConfig:
    def test_ffmpeg_command_contains_hwupload_filter(self, tmp_path):
        # VAAPI requires uploading frames to GPU memory via hwupload.
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path))
        assert "format=nv12,hwupload" in command

    def test_ffmpeg_command_uses_vaapi_encoder(self, tmp_path):
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path))
        assert "h264_vaapi" in command

    def test_ffmpeg_command_does_not_force_raw_video_format(self, tmp_path):
        # File inputs carry their own headers; -f rawvideo would scramble them.
        command = FlareEngine("ffmpeg").build(_ffmpeg_request(tmp_path))
        assert "-f" not in command
        assert "rawvideo" not in command

    def test_custom_vaapi_device_in_ffmpeg_command(self, tmp_path):
        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
            vaapi_device="/dev/dri/renderD129",
        )
        assert "/dev/dri/renderD129" in FlareEngine("ffmpeg").build(req)

    def test_vaapi_device_pinned_in_gstreamer_pipeline(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
            vaapi_device="/dev/dri/renderD129",
        )
        pipeline = FlareEngine("gstreamer").gst_parse_launch(req)
        assert "device-path=/dev/dri/renderD129" in pipeline

    @pytest.mark.parametrize("bitrate,expected_kbps", [
        ("4M", 4000),
        ("500K", 500),
        ("1G", 1_000_000),
        ("8000", 8000),
    ])
    def test_bitrate_string_converted_to_kbps(self, bitrate, expected_kbps):
        assert GStreamerEngine._bitrate_kbps(bitrate) == expected_kbps

    def test_bitrate_embedded_in_gstreamer_pipeline(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
            bitrate="4M",
        )
        assert "bitrate=4000" in FlareEngine("gstreamer").gst_parse_launch(req)

    def test_num_buffers_in_gstreamer_pipeline(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
            num_buffers=60,
        )
        assert "num-buffers=60" in FlareEngine("gstreamer").gst_parse_launch(req)

    def test_test_pattern_in_gstreamer_pipeline(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
            test_pattern="ball",
        )
        assert "pattern=ball" in FlareEngine("gstreamer").gst_parse_launch(req)

    def test_resolution_and_framerate_in_gstreamer_caps(self, tmp_path):
        req = EncodeRequest(
            backend="gstreamer", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
            width=1280, height=720, fps=25,
        )
        pipeline = FlareEngine("gstreamer").gst_parse_launch(req)

        assert "width=1280" in pipeline
        assert "height=720" in pipeline
        assert "framerate=25/1" in pipeline


# ---------------------------------------------------------------------------
# Suite 3 – Encoder availability detection
# Validates that every hardware-failure pattern is recognized across both
# backends, that success logs are not false-positived, and that a non-zero
# return code without a known pattern is also treated as unavailable.
# ---------------------------------------------------------------------------


class TestEncoderAvailabilityDetection:
    @pytest.mark.parametrize("pattern", HARDWARE_FAILURE_PATTERNS)
    def test_ffmpeg_detects_each_failure_pattern(self, tmp_path, pattern):
        result = FlareEngine("ffmpeg").run(
            _ffmpeg_request(tmp_path), runner=_err_runner(stderr=pattern)
        )
        assert result.encoder_available is False

    @pytest.mark.parametrize("pattern", HARDWARE_FAILURE_PATTERNS)
    def test_gstreamer_detects_each_failure_pattern(self, tmp_path, pattern):
        result = FlareEngine("gstreamer").run(
            _gst_request(tmp_path), runner=_err_runner(stderr=pattern)
        )
        assert result.encoder_available is False

    def test_ffmpeg_success_marks_encoder_available(self, tmp_path):
        result = FlareEngine("ffmpeg").run(
            _ffmpeg_request(tmp_path),
            runner=_ok_runner("[h264_vaapi @ 0xdeadbeef] Using device /dev/dri/renderD128"),
        )
        assert result.encoder_available is True

    def test_gstreamer_success_marks_encoder_available(self, tmp_path):
        result = FlareEngine("gstreamer").run(
            _gst_request(tmp_path),
            runner=_ok_runner("Setting pipeline to PLAYING\nEOS on shutdown enabled"),
        )
        assert result.encoder_available is True

    def test_nonzero_returncode_without_known_pattern_marks_unavailable(self, tmp_path):
        result = FlareEngine("ffmpeg").run(
            _ffmpeg_request(tmp_path),
            runner=_err_runner(stderr="Segmentation fault (core dumped)"),
        )
        assert result.encoder_available is False

    def test_dev_dri_path_in_success_log_is_not_a_false_positive(self, tmp_path):
        """Regression: /dev/dri path appears in success messages; must not trigger failure."""
        result = FlareEngine("ffmpeg").run(
            _ffmpeg_request(tmp_path),
            runner=_ok_runner("Using device '/dev/dri/renderD128' as encoder device"),
        )
        assert result.encoder_available is True

    @pytest.mark.parametrize("backend,codec", [
        ("ffmpeg", "h264"), ("ffmpeg", "hevc"), ("ffmpeg", "av1"),
        ("gstreamer", "h264"), ("gstreamer", "hevc"), ("gstreamer", "av1"),
    ])
    def test_all_codec_backend_combos_report_available_on_success(self, tmp_path, backend, codec):
        if backend == "ffmpeg":
            req = _ffmpeg_request(tmp_path, codec)
        else:
            req = _gst_request(tmp_path, codec)
        result = FlareEngine(backend).run(req, runner=_ok_runner("frame=30"))
        assert result.encoder_available is True


# ---------------------------------------------------------------------------
# Suite 4 – Quality metrics
# Validates PSNR/SSIM parsing, edge-cases (partial/missing output), that
# metrics are only triggered on a successful encode with a reference path,
# and that the generated metrics command structure is correct.
# ---------------------------------------------------------------------------


class TestQualityMetrics:
    _PSNR = "[Parsed_psnr_0] PSNR y:40.0 u:42.0 v:42.5 average:41.1 min:39.2 max:42.8"
    _SSIM = "[Parsed_ssim_1] SSIM Y:0.991 U:0.992 V:0.992 All:0.9918 (20.87)"

    def test_psnr_parsed(self):
        assert QualityMetricsRunner().parse_output(self._PSNR).psnr == pytest.approx(41.1)

    def test_ssim_parsed(self):
        assert QualityMetricsRunner().parse_output(self._SSIM).ssim == pytest.approx(0.9918)

    def test_both_parsed_together(self):
        metrics = QualityMetricsRunner().parse_output(f"{self._PSNR}\n{self._SSIM}")
        assert metrics.psnr == pytest.approx(41.1)
        assert metrics.ssim == pytest.approx(0.9918)

    def test_missing_psnr_returns_none(self):
        assert QualityMetricsRunner().parse_output(self._SSIM).psnr is None

    def test_missing_ssim_returns_none(self):
        assert QualityMetricsRunner().parse_output(self._PSNR).ssim is None

    def test_empty_output_returns_none_for_both(self):
        metrics = QualityMetricsRunner().parse_output("no metrics here")
        assert metrics.psnr is None
        assert metrics.ssim is None

    def test_raw_output_preserved(self):
        raw = "arbitrary ffmpeg output"
        assert QualityMetricsRunner().parse_output(raw).raw_output == raw

    def test_metrics_command_uses_lavfi_with_psnr_and_ssim(self):
        cmd = QualityMetricsRunner().build_command("ref.mp4", "dist.mp4")
        joined = " ".join(cmd)
        assert "-lavfi" in cmd
        assert "psnr" in joined
        assert "ssim" in joined

    def test_metrics_run_after_successful_encode(self, tmp_path):
        calls = []

        def fake_runner(command, **_kwargs):
            calls.append(command)
            stderr = f"{self._PSNR}\n{self._SSIM}" if "-lavfi" in command else "frame=60"
            return subprocess.CompletedProcess(
                args=command, returncode=0, stdout="", stderr=stderr
            )

        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
            reference_path=str(tmp_path / "ref.mp4"),
        )
        result = FlareEngine("ffmpeg").run(req, runner=fake_runner)

        assert result.metrics is not None
        assert result.metrics.psnr == pytest.approx(41.1)
        assert result.metrics.ssim == pytest.approx(0.9918)
        assert len(calls) == 3  # encode + metrics + bitrate probe

    def test_metrics_not_run_after_failed_encode(self, tmp_path):
        calls = []

        def fake_runner(command, **_kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(
                args=command, returncode=1, stdout="", stderr="error"
            )

        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
            reference_path=str(tmp_path / "ref.mp4"),
        )
        result = FlareEngine("ffmpeg").run(req, runner=fake_runner)

        assert result.metrics is None
        assert len(calls) == 1  # encode only, no metrics or probe call

    def test_metrics_not_run_without_reference_path(self, tmp_path):
        calls = []

        def fake_runner(command, **_kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(
                args=command, returncode=0, stdout="", stderr="frame=60"
            )

        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
        )
        result = FlareEngine("ffmpeg").run(req, runner=fake_runner)

        assert result.metrics is None
        assert len(calls) == 2  # encode + bitrate probe (no reference, no metrics)


# ---------------------------------------------------------------------------
# Suite 5 – Validation guards
# Validates that unsupported backends/codecs and missing required arguments
# are rejected eagerly with descriptive errors before any subprocess is run.
# ---------------------------------------------------------------------------


class TestValidationGuards:
    def test_invalid_backend_raises_on_engine_init(self):
        with pytest.raises(ValueError, match="Unsupported backend"):
            FlareEngine("nvenc")

    def test_unsupported_codec_raises_on_build(self, tmp_path):
        req = EncodeRequest(
            backend="ffmpeg", codec="vp9",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
        )
        with pytest.raises(ValueError, match="Unsupported codec"):
            FlareEngine("ffmpeg").build(req)

    def test_ffmpeg_without_input_path_raises(self, tmp_path):
        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=None,
            output_path=str(tmp_path / "out.mp4"),
        )
        with pytest.raises(ValueError, match="input path"):
            FlareEngine("ffmpeg").build(req)

    def test_gst_parse_launch_on_ffmpeg_engine_raises(self, tmp_path):
        with pytest.raises(ValueError, match="gstreamer backend"):
            FlareEngine("ffmpeg").gst_parse_launch(_ffmpeg_request(tmp_path))

    def test_request_backend_mismatch_raises_on_run(self, tmp_path):
        req = EncodeRequest(
            backend="nvenc", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
        )
        with pytest.raises(ValueError, match="Unsupported backend"):
            FlareEngine("ffmpeg").run(req)


# ---------------------------------------------------------------------------
# Suite 6 – Fetch command
# Validates the clip catalog, download helpers, skip-if-cached logic,
# FFmpeg-based transcoding, failure handling, and the listing function.
# ---------------------------------------------------------------------------


class TestFetchCommand:
    def test_catalog_contains_required_clips(self):
        from flare.cli import _CLIP_CATALOG

        for expected in ("akiyo", "foreman", "bbb"):
            assert expected in _CLIP_CATALOG

    def test_bbb_clip_is_flagged_as_via_ffmpeg(self):
        from flare.cli import _CLIP_CATALOG

        assert _CLIP_CATALOG["bbb"].via_ffmpeg is True

    def test_direct_clips_are_not_via_ffmpeg(self):
        from flare.cli import _CLIP_CATALOG

        for name in ("akiyo", "foreman"):
            assert _CLIP_CATALOG[name].via_ffmpeg is False

    def test_direct_download_writes_file(self, tmp_path, monkeypatch):
        import urllib.request as _ur

        from flare.cli import _download_direct

        def fake_retrieve(url, dest, reporthook=None):
            Path(dest).write_bytes(b"Y4 fake")

        monkeypatch.setattr(_ur, "urlretrieve", fake_retrieve)
        dest = tmp_path / "clip.y4m"
        _download_direct("https://example.com/clip.y4m", dest)

        assert dest.read_bytes() == b"Y4 fake"

    def test_ffmpeg_download_invokes_ffmpeg_with_url(self, tmp_path, monkeypatch):
        from flare.cli import _download_ffmpeg

        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(subprocess, "run", fake_run)
        _download_ffmpeg(
            "https://example.com/bbb.mp4", tmp_path / "bbb.y4m", ["-t", "15"]
        )

        assert calls[0][0] == "ffmpeg"
        assert "https://example.com/bbb.mp4" in calls[0]
        assert "-t" in calls[0]
        assert "15" in calls[0]

    def test_ffmpeg_download_raises_on_failure(self, tmp_path, monkeypatch):
        from flare.cli import _download_ffmpeg

        monkeypatch.setattr(
            subprocess, "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "no such file"),
        )
        with pytest.raises(RuntimeError, match="FFmpeg transcoding failed"):
            _download_ffmpeg("https://bad.url/x.mp4", tmp_path / "x.y4m", [])

    def test_fetch_skips_existing_file_without_force(self, tmp_path, capsys):
        import argparse

        from flare import cli

        existing = tmp_path / "akiyo.y4m"
        existing.write_bytes(b"existing content")
        args = argparse.Namespace(
            clip="akiyo", cache_dir=str(tmp_path), force=False
        )
        args.list = False

        cli.cmd_fetch(args)

        assert "Already downloaded" in capsys.readouterr().out

    def test_fetch_list_shows_all_clips(self, capsys):
        from flare.cli import _CLIP_CATALOG, _list_clips

        _list_clips()
        out = capsys.readouterr().out

        for name in _CLIP_CATALOG:
            assert name in out


# ---------------------------------------------------------------------------
# Suite 7 – GPU monitor
# Validates sysfs path detection, background polling, busy-% calculation,
# frequency tracking, unavailable fallback, and stats() correctness.
# ---------------------------------------------------------------------------


class TestGpuMonitor:
    def test_unavailable_when_no_sysfs_path(self):
        from flare.gpu import GpuMonitor

        m = GpuMonitor(rc6_path=None, freq_path=None)
        assert m.available is False

    def test_stats_returns_unavailable_struct_when_no_path(self):
        from flare.gpu import GpuMonitor

        m = GpuMonitor(rc6_path=None, freq_path=None)
        s = m.stats()
        assert s.available is False
        assert s.busy_pct_avg is None
        assert s.samples == 0

    def test_available_when_rc6_path_provided(self, tmp_path):
        from flare.gpu import GpuMonitor

        rc6 = tmp_path / "rc6_residency_ms"
        rc6.write_text("1000")
        m = GpuMonitor(rc6_path=rc6)
        assert m.available is True

    def test_busy_100_when_rc6_does_not_increase(self, tmp_path):
        """If rc6 stays constant the GPU was fully busy."""
        from flare.gpu import GpuMonitor

        rc6 = tmp_path / "rc6_residency_ms"
        rc6.write_text("5000")  # frozen value
        with GpuMonitor(rc6_path=rc6) as m:
            time.sleep(0.7)
        s = m.stats()
        assert s.available is True
        assert s.samples >= 1
        assert s.busy_pct_avg == pytest.approx(100.0, abs=1.0)
        assert s.busy_pct_peak == pytest.approx(100.0, abs=1.0)

    def test_busy_0_when_rc6_increases_at_wall_rate(self, tmp_path):
        """If rc6 advances at the same rate as wall time the GPU was idle."""
        from flare.gpu import GpuMonitor

        rc6 = tmp_path / "rc6_residency_ms"
        rc6.write_text("0")

        # Background thread increments rc6 in sync with wall time
        stop = threading.Event()

        def _advance_rc6():
            start = time.monotonic()
            while not stop.wait(0.05):
                elapsed_ms = int((time.monotonic() - start) * 1000)
                rc6.write_text(str(elapsed_ms))

        t = threading.Thread(target=_advance_rc6, daemon=True)
        t.start()
        with GpuMonitor(rc6_path=rc6) as m:
            time.sleep(0.7)
        stop.set()
        t.join()
        s = m.stats()
        assert s.busy_pct_avg == pytest.approx(0.0, abs=10.0)

    def test_freq_samples_tracked(self, tmp_path):
        from flare.gpu import GpuMonitor

        rc6 = tmp_path / "rc6.txt"
        freq = tmp_path / "freq.txt"
        rc6.write_text("1000")
        freq.write_text("800")
        with GpuMonitor(rc6_path=rc6, freq_path=freq) as m:
            time.sleep(0.6)
        s = m.stats()
        assert s.freq_mhz_avg == pytest.approx(800, abs=1)
        assert s.freq_mhz_peak == pytest.approx(800, abs=1)

    def test_context_manager_is_noop_when_unavailable(self):
        from flare.gpu import GpuMonitor

        # Should not raise even when no sysfs path is present
        with GpuMonitor(rc6_path=None) as m:
            pass
        assert m.stats().available is False

    def test_measure_classmethod_returns_stats(self, tmp_path):
        from flare.gpu import GpuMonitor

        rc6 = tmp_path / "rc6.txt"
        rc6.write_text("1000")  # frozen — GPU fully busy
        s = GpuMonitor.measure(0.4, rc6_path=rc6)
        assert s.available is True
        assert s.samples >= 1
        assert s.busy_pct_avg == pytest.approx(100.0, abs=1.0)

    def test_measure_unavailable_when_no_path(self):
        from flare.gpu import GpuMonitor

        s = GpuMonitor.measure(0.1, rc6_path=None)
        assert s.available is False
        assert s.samples == 0


# ---------------------------------------------------------------------------
# Suite 8 – Bitrate probe
# Validates BitrateProbe command construction, ffprobe output parsing,
# bits/s → kbps conversion, edge cases, and ExecutionResult integration.
# ---------------------------------------------------------------------------


class TestBitrateProbe:
    def test_command_uses_ffprobe(self):
        cmd = BitrateProbe().build_command("/tmp/out.mp4")
        assert cmd[0] == "ffprobe"

    def test_command_selects_video_stream(self):
        cmd = BitrateProbe().build_command("/tmp/out.mp4")
        assert "-select_streams" in cmd
        assert "v:0" in cmd

    def test_command_includes_path(self):
        cmd = BitrateProbe().build_command("/tmp/out.mp4")
        assert "/tmp/out.mp4" in cmd

    def test_parse_output_converts_to_kbps(self):
        # ffprobe reports bit_rate in bits/s
        assert BitrateProbe().parse_output("bit_rate=6000000") == 6000

    def test_parse_output_rounds_down(self):
        assert BitrateProbe().parse_output("bit_rate=6500999") == 6500

    def test_parse_output_returns_none_on_missing(self):
        assert BitrateProbe().parse_output("") is None
        assert BitrateProbe().parse_output("bit_rate=N/A") is None

    def test_actual_bitrate_set_on_successful_encode(self, tmp_path):
        """actual_bitrate_kbps must be populated when the encode succeeds."""

        def fake_runner(command, **_kwargs):
            # Return fake ffprobe output for the probe call, empty for encode
            stdout = "bit_rate=5000000" if "ffprobe" in command else ""
            return subprocess.CompletedProcess(
                args=command, returncode=0, stdout=stdout, stderr=""
            )

        req = EncodeRequest(
            backend="ffmpeg", codec="h264",
            input_path=str(tmp_path / "in.y4m"),
            output_path=str(tmp_path / "out.mp4"),
            bitrate="6M",
        )
        result = FlareEngine("ffmpeg").run(req, runner=fake_runner)
        assert result.actual_bitrate_kbps == 5000

    def test_actual_bitrate_none_on_failed_encode(self, tmp_path):
        result = FlareEngine("ffmpeg").run(
            EncodeRequest(
                backend="ffmpeg", codec="h264",
                input_path=str(tmp_path / "in.y4m"),
                output_path=str(tmp_path / "out.mp4"),
            ),
            runner=_err_runner(),
        )
        assert result.actual_bitrate_kbps is None

    @pytest.mark.parametrize("bitrate,expected_kbps", [
        ("6M", 6000),
        ("500K", 500),
        ("2G", 2_000_000),
    ])
    def test_target_bitrate_parsed_correctly(self, bitrate, expected_kbps):
        assert GStreamerEngine._bitrate_kbps(bitrate) == expected_kbps
