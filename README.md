# Flare

Flare validates video encoder with interchangeable FFmpeg and GStreamer backends.

## Scope

- H.264, HEVC, and AV1 encode validation across FFmpeg and GStreamer
- GStreamer synthetic video via `videotestsrc` — no input file required for smoke tests
- PSNR and SSIM quality metrics computed by FFmpeg after each encode run
- Five focused test suites runnable directly from the CLI without a physical GPU
- GitHub Actions CI gates the Snap build on lint and test results

## Test Suites

| Suite | Class | What it validates |
|---|---|---|
| `pipeline` | `TestPipelineBuilder` | Encoder elements, flags, `videotestsrc` source, AV1 parser quirks |
| `config` | `TestEncodeRequestConfig` | Resolution, FPS, device path, bitrate conversion, caps string |
| `availability` | `TestEncoderAvailabilityDetection` | Every hardware-failure pattern, success path, false-positive regression |
| `metrics` | `TestQualityMetrics` | PSNR/SSIM parsing, edge-cases, metrics trigger conditions |
| `validation` | `TestValidationGuards` | Bad backend, unsupported codec, missing input, backend mismatch |
| `fetch` | `TestFetchCommand` | Clip catalog, download helpers, skip-if-cached behaviour |
| `gpu` | `TestGpuMonitor` | sysfs path detection, RC6 polling, busy-% and frequency calculation |

## Local Development

```bash
python -m pip install -e .[dev]
ruff check .
pytest
```

## Usage

### Run all test suites

```bash
flare test
```

### Run a specific suite

```bash
flare test --suite availability
flare test --suite metrics --verbose   # print failure details inline
flare test --suite pipeline --json     # machine-readable output
```

### Dry-run an encode (print pipeline/command without executing)

```bash
# GStreamer — no input file needed
flare encode --backend gstreamer --codec h264 --output out.mp4 --dry-run

# FFmpeg — requires an input file
flare encode --backend ffmpeg --codec hevc --input sample.y4m --output out.mp4 --dry-run
```

### Run a real hardware encode

```bash
flare encode --backend gstreamer --codec h264 --output out.mp4 \
  --num-buffers 300 --test-pattern smpte

# With PSNR/SSIM quality metrics
flare encode --backend gstreamer --codec h264 --output out.mp4 \
  --reference reference.mp4
```

### Override defaults

```bash
flare encode --backend gstreamer --codec av1 --output out.mp4 \
  --device /dev/dri/renderD129 --num-buffers 60 --test-pattern ball
```

## Snap

### Prerequisites

```bash
sudo snap install snapcraft --classic
sudo snap install multipass          # default build provider (LXD also supported)
```

### Build

```bash
snapcraft pack
```

Snapcraft builds inside an isolated Multipass VM and produces a `flare_*.snap` file in the current directory. The GitHub Actions workflow does the same automatically after the test job passes.

### Install locally

```bash
sudo snap install flare_*.snap --dangerous   # --dangerous = local/unsigned snap
```

### Connect the GPU interface

The snap requires the `opengl` and `hardware-observe` plugs to access the VA-API render node. On Ubuntu with `snapd` these connect automatically on install. If they do not:

```bash
sudo snap connect flare:opengl
sudo snap connect flare:hardware-observe
```
