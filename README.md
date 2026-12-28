# Whisper Dictate

Push-to-talk speech-to-text daemon for Wayland. Hold a hotkey to record, release to transcribe and type anywhere.

## Features

- **Push-to-talk**: Hold hotkey to record, release to transcribe
- **Auto-type**: Transcribed text is typed automatically via `ydotool`
- **Clipboard fallback**: Falls back to clipboard if `ydotool` fails
- **Desktop notifications**: Visual feedback for recording/transcription status
- **GPU-accelerated**: Cohere Transcribe 2 Nano (Q8_0) via CrispASR on CUDA — ~0.5 GB weights, 100% local
- **Clean transcripts**: Filler words and repetitions stripped by default (`TRANSCRIPT_MODE`)
- **Multi-keyboard**: Monitors all keyboard devices simultaneously

## Requirements

- Python 3.8+
- CUDA-compatible NVIDIA GPU (tested on RTX 3050 6GB)
- Wayland compositor (GNOME, KDE, Sway, etc.)

### System Dependencies

```bash
# Ubuntu/Debian
sudo apt install wl-clipboard libnotify-bin libportaudio2

# Arch
sudo pacman -S wl-clipboard libnotify portaudio
```

### Python Dependencies

```bash
# GPU build (CUDA wheel bundles the native CrispASR library, ggml-based)
./whisper/bin/pip install crispasr --extra-index-url https://crispstrobe.github.io/CrispASR/whl/cuda/
./whisper/bin/pip install evdev sounddevice numpy
```

> The original `whisper-dictate-v2.py` (faster-whisper) is still in the repo but unmaintained;
> `cohere-dictate.py` is the active daemon. CPU-only fallback: `pip install crispasr` (plain PyPI wheel).

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/whisper-dictate.git
cd whisper-dictate
```

2. Create a virtual environment with `uv` (recommended) or `venv`:

```bash
# Using uv (fast)
uv venv whisper
source whisper/bin/activate

# Using venv
python3 -m venv whisper
source whisper/bin/activate
```

3. Install dependencies:

```bash
./whisper/bin/pip install crispasr --extra-index-url https://crispstrobe.github.io/CrispASR/whl/cuda/
./whisper/bin/pip install evdev sounddevice numpy
```

4. Download the model weights into this folder (single 504 MB GGUF file, no HF cache in `~`):

```bash
HF_HUB_DISABLE_SYMLINKS=1 hf download cstr/cohere-transcribe-2.0-nano-GGUF \
    cohere-transcribe-2-nano-q8_0.gguf --local-dir models/cohere-nano-q8
```

`cohere-dictate.py` expects the weights at `models/cohere-nano-q8/cohere-transcribe-2-nano-q8_0.gguf`
and forces CUDA via `COHERE_DEVICE=cuda`.

4. Add your user to the `input` group (required for keyboard access):

```bash
sudo usermod -aG input $USER
```

**Log out and back in** (or reboot) for the group change to take effect.

## Usage

### Quick Start

```bash
./cohere-dictate.py
```

Hold **Right Alt** (default hotkey) to record, release to transcribe and type. Wait for the "Ready!" notification before pressing the hotkey.

### Run From Anywhere

Create a symlink so `whisper-dictate` works in any terminal:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/cohere-dictate.py" ~/.local/bin/whisper-dictate
```

Make sure `~/.local/bin` is in your PATH (it usually is by default on Ubuntu/Debian). If not, add this to `~/.bashrc`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Then reload with `source ~/.bashrc`. Now you can run `whisper-dictate` from anywhere — no need to cd into the folder or activate the venv manually.

### Finding Your Hotkey

To find your keyboard's key code:

```bash
python3 -m evdev.evtest
```

Press your desired key and note the `KEY_*` value, then update `HOTKEY_CODE` in the script.

## Configuration

Edit the top of `cohere-dictate.py`:

```python
HOTKEY_CODE     = "KEY_RIGHTALT"   # Your hotkey (see "Finding Your Hotkey")
MODEL_PATH      = "models/cohere-nano-q8/cohere-transcribe-2-nano-q8_0.gguf"
LANGUAGE        = None             # None = auto-detect | "en","de","fr","es","pt","it","nl","pl","el","ar","zh","ja","ko","vi"
TRANSCRIPT_MODE = "clean"          # "clean" removes fillers/repetitions | "verbatim" keeps them
SHOW_NOTIFY     = True             # Desktop pop-ups
MIN_DURATION    = 0.3              # Minimum recording duration (seconds)
```

GPU is forced with `COHERE_DEVICE=cuda` (set in the script before the session is created).
Note: Cohere supports only 14 languages — there is no Hindi/Marathi.

### Model

Cohere Transcribe 2 Nano (450M params), Q8_0 GGUF via CrispASR:

| Quant | Size on disk | Accuracy vs BF16 reference |
|-------|-------------|------------------------------|
| Q8_0 (used here) | 504 MB | Identical WER on a 5,010-clip benchmark |
| Q4_K | 284 MB | Small loss (not used) |
| BF16 (official safetensors) | 912 MB | Reference |

## How It Works

1. **Recording**: Captures audio from your microphone while hotkey is held
2. **Transcription**: On key release, CrispASR transcribes the full clip on the GPU (Cohere Transcribe 2 Nano Q8_0, CUDA)
3. **Text Injection**: Uses `ydotool` to type text; falls back to clipboard if unavailable

## Troubleshooting

### "No keyboard devices found"

- Ensure you're in the `input` group: `groups | grep input`
- Log out and back in after adding the group
- Check device permissions: `ls -la /dev/input/`

### "ydotool failed"

- Ensure `ydotoold` is running: `sudo ydotoold &`
- Or the script will automatically start it
- Check ydotool permissions: `sudo chmod 666 /dev/uinput`

### "model not found" at startup

- Weights live in `./models/cohere-nano-q8/` in this folder (git-ignored), not in the HF cache
- Re-run the download command from Installation step 4

### GPU not being used

- The script sets `COHERE_DEVICE=cuda`; make sure the **CUDA wheel** is installed (Installation step 3), not the plain CPU wheel
- The CUDA wheel needs system CUDA runtime libraries (`libcudart`, `libcublas`) on the loader path
- Verify the GPU is visible: `nvidia-smi`

### High latency

- Close other GPU-intensive applications (model itself is ~0.5 GB)
- Check `nvidia-smi` that no other process is saturating the GPU

## License

MIT
