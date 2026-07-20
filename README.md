# Whisper Dictate

Push-to-talk speech-to-text daemon for Wayland. Hold a hotkey to record, release to transcribe and type anywhere.

## Features

- **Push-to-talk**: Hold hotkey to record, release to transcribe
- **Live preview**: See transcription results as you speak (terminal only)
- **Auto-type**: Transcribed text is typed automatically via `ydotool`
- **Clipboard fallback**: Falls back to clipboard if `ydotool` fails
- **Desktop notifications**: Visual feedback for recording/transcription status
- **GPU-accelerated**: Uses CUDA for fast transcription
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
pip install evdev faster-whisper sounddevice numpy
```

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
pip install evdev faster-whisper sounddevice numpy
```

4. Add your user to the `input` group (required for keyboard access):

```bash
sudo usermod -aG input $USER
```

**Log out and back in** (or reboot) for the group change to take effect.

## Usage

### Quick Start

```bash
./whisper-dictate-v2.py
```

Hold **Right Alt** (default hotkey) to record, release to transcribe and type. Wait for the "Ready!" notification before pressing the hotkey.

### Run From Anywhere

Create a symlink so `whisper-dictate` works in any terminal:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/whisper-dictate-v2.py" ~/.local/bin/whisper-dictate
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

Edit the top of `whisper-dictate-v2.py`:

```python
HOTKEY_CODE  = "KEY_RIGHTALT"   # Your hotkey (see "Finding Your Hotkey")
MODEL_SIZE   = "medium"         # tiny | base | small | medium | large-v3
DEVICE       = "cuda"           # cuda | cpu
COMPUTE_TYPE = "int8_float16"   # Safe for RTX 3050 6GB
LANGUAGE     = None             # None = auto-detect | "en" | "hi" | "mr"
SHOW_NOTIFY  = True             # Desktop pop-ups
MIN_DURATION = 0.3              # Minimum recording duration (seconds)
```

### Model Sizes

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| `tiny` | Fastest | Low | ~1 GB |
| `base` | Fast | Medium | ~1 GB |
| `small` | Medium | Good | ~2 GB |
| `medium` | Slow | Great | ~5 GB |
| `large-v3` | Slowest | Best | ~10 GB |

## How It Works

1. **Recording**: Captures audio from your microphone while hotkey is held
2. **Live Preview**: Transcribes audio chunks every 2 seconds (displayed in terminal only)
3. **Final Transcription**: On key release, transcribes the full audio and types it
4. **Text Injection**: Uses `ydotool` to type text; falls back to clipboard if unavailable

## Troubleshooting

### "No keyboard devices found"

- Ensure you're in the `input` group: `groups | grep input`
- Log out and back in after adding the group
- Check device permissions: `ls -la /dev/input/`

### "ydotool failed"

- Ensure `ydotoold` is running: `sudo ydotoold &`
- Or the script will automatically start it
- Check ydotool permissions: `sudo chmod 666 /dev/uinput`

### Model not downloading

- Models are cached in `./models/` directory
- Check internet connection on first run
- Manually download from Hugging Face if needed

### High latency

- Use a smaller model (`tiny` or `base`)
- Ensure CUDA is installed and working: `nvidia-smi`
- Close other GPU-intensive applications

## License

MIT
