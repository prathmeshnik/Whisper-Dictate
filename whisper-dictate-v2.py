#!/home/nik/vs/Whisper-Dictate/whisper/bin/python3
"""
whisper-dictate (evdev edition) — Pure Wayland push-to-talk STT daemon.
Hold the hotkey to record, release to transcribe and type anywhere.

Setup:
    pip install evdev faster-whisper sounddevice numpy
    sudo apt install wl-clipboard libnotify-bin libportaudio2
    sudo usermod -aG input $USER   <- LOG OUT and back in after this
"""

import asyncio
import os
import sys
import time
import threading
import subprocess

os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

import numpy as np
import sounddevice as sd
import evdev
from evdev import InputDevice, ecodes
from faster_whisper import WhisperModel

# ── Config ────────────────────────────────────────────────────────────────────
HOTKEY_CODE  = "KEY_RIGHTALT"   # Find your key code: python3 -m evdev.evtest
                                  # Common:
                                  #   KEY_RIGHTCTRL  -> Right Ctrl
                                  #   KEY_RIGHTALT   -> Right Alt
                                  #   KEY_CAPSLOCK   -> Caps Lock
                                  #   KEY_F9         -> F9
                                  #   KEY_RIGHTMETA  -> Right Super/Win

MODEL_SIZE   = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "models",
    sys.argv[1] if len(sys.argv) > 1 else "medium",
)  # whisper-dictate [small|medium] — default medium
SAMPLE_RATE  = 16000
DEVICE       = "cuda"
COMPUTE_TYPE = "int8_float16"     # Safe for RTX 3050 6GB (avoids float16 NaN)
LANGUAGE     = None               # None = auto-detect | "en" | "hi" | "mr"
SHOW_NOTIFY  = True               # Desktop pop-ups (needs libnotify-bin)
MIN_DURATION = 0.3                # Seconds — skip accidental taps shorter than this
DOUBLE_TAP_WINDOW = 0.4           # Seconds — double-press hotkey within this toggles continuous listening
# ─────────────────────────────────────────────────────────────────────────────

_recording      = False
_audio_chunks   = []
_model          = None
_hotkey_held    = False           # Debounce: ignore kernel key-repeat events
_lock           = threading.Lock()
_toggle         = False           # Continuous listening (double-press hotkey to enter/exit)
_last_tap_up    = None            # Normal mode: monotonic time of last key-up (enter detection)
_toggle_tap_up  = None            # Toggle mode: monotonic time of an arming tap-up (exit detection)
_press_ignore_up = False          # The entering/exiting press's release must not trigger anything



# ── Notifications ─────────────────────────────────────────────────────────────

def notify(title, body="", icon="audio-input-microphone"):
    if not SHOW_NOTIFY:
        return
    try:
        subprocess.Popen(
            ["notify-send", "-i", icon, "-t", "1000", title, body],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        pass


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    global _model
    print("[whisper-dictate] Loading Whisper model...")
    _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE, local_files_only=True)
    print(f"[whisper-dictate] Ready. Hold {HOTKEY_CODE} to dictate.")
    notify("Whisper Dictate", "Ready! Hold the hotkey to speak.")


# ── Audio recording ───────────────────────────────────────────────────────────

def _audio_callback(indata, frames, time_info, status):
    if _recording:
        _audio_chunks.append(indata.copy())


def _record_loop():
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1,
        dtype="float32", callback=_audio_callback
    ):
        while _recording:
            time.sleep(0.05)


# ── Transcription + typing ────────────────────────────────────────────────────

def _transcribe_and_type(chunks):
    if not chunks:
        return

    audio = np.concatenate(chunks, axis=0).flatten()

    if len(audio) < SAMPLE_RATE * MIN_DURATION:
        return

    if _model is None:
        return

    segments, _ = _model.transcribe(audio, beam_size=5, language=LANGUAGE)
    text = " ".join(s.text.strip() for s in segments).strip()

    if text:
        print(f"[whisper-dictate] -> {text}")
        if not _hotkey_held:
            _type_text(text)
            short = text[:72] + ("..." if len(text) > 72 else "")
            notify("Typed + copied", short, icon="emblem-ok-symbolic")
        else:
            _copy_to_clipboard(text)
            notify("Copied to clipboard", "Press Ctrl+V to paste")


def _copy_to_clipboard(text):
    proc = subprocess.Popen(["wl-copy"], stdin=subprocess.PIPE)
    proc.communicate(text.encode())


def _type_text(text):
    _copy_to_clipboard(text)
    try:
        # key-delay 0 = max speed; default 12ms between keystrokes
        subprocess.run(
            ["ydotool", "type", "--key-delay", "0", text],
            check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[whisper-dictate] ydotool type failed: {e} — text left in clipboard")


# ── Hotkey state machine ──────────────────────────────────────────────────────

def _start_recording():
    global _recording, _audio_chunks
    with _lock:
        _recording = True
        _audio_chunks = []
    print("[whisper-dictate] Recording...")
    notify("Recording", "Speak now...")
    threading.Thread(target=_record_loop, daemon=True).start()


def _stop_and_transcribe():
    global _recording, _audio_chunks
    with _lock:
        _recording = False
        chunks = list(_audio_chunks)
    threading.Thread(target=_transcribe_and_type, args=(chunks,), daemon=True).start()


def on_key_down():
    global _hotkey_held, _toggle, _last_tap_up, _toggle_tap_up, _press_ignore_up
    if _hotkey_held:
        return  # Ignore kernel key-repeat (event.value == 2)
    _hotkey_held = True
    now = time.monotonic()

    if _toggle:
        # A tap whose release armed exit detection, followed quickly by this press -> exit toggle
        if _toggle_tap_up is not None and now - _toggle_tap_up <= DOUBLE_TAP_WINDOW:
            _toggle = False
            _toggle_tap_up = None
            _press_ignore_up = True
            print("[whisper-dictate] Continuous listening OFF")
            _stop_and_transcribe()
        return  # Already recording; taps here never (re)start anything

    if _last_tap_up is not None and now - _last_tap_up <= DOUBLE_TAP_WINDOW:
        _toggle = True
        _press_ignore_up = True
        _toggle_tap_up = None
        _last_tap_up = None
        print("[whisper-dictate] Continuous listening ON (double-press hotkey to stop)")
    _start_recording()


def on_key_up():
    global _hotkey_held, _last_tap_up, _toggle_tap_up, _press_ignore_up
    if not _hotkey_held:
        return
    _hotkey_held = False
    if _press_ignore_up:
        _press_ignore_up = False
        return
    if _toggle:
        _toggle_tap_up = time.monotonic()  # Arm exit detection; keep recording
        return
    _last_tap_up = time.monotonic()
    _stop_and_transcribe()


# ── evdev keyboard discovery ──────────────────────────────────────────────────

def find_keyboards():
    """Return all /dev/input/ devices that look like real keyboards."""
    keyboards = []
    for path in evdev.list_devices():
        try:
            dev = InputDevice(path)
            caps = dev.capabilities()
            # Must have EV_KEY events AND basic letter keys (not just media buttons)
            if ecodes.EV_KEY in caps and ecodes.KEY_A in caps[ecodes.EV_KEY]:
                keyboards.append(dev)
        except (PermissionError, OSError):
            pass
    return keyboards


# ── Async event loop (one coroutine per keyboard device) ─────────────────────

async def monitor_device(device):
    hotkey_scancode = ecodes.ecodes.get(HOTKEY_CODE)
    if hotkey_scancode is None:
        print(f"[whisper-dictate] ERROR: Unknown key code '{HOTKEY_CODE}'")
        print("  Run: python3 -m evdev.evtest   to see key codes as you press them")
        return

    print(f"[whisper-dictate] Watching: {device.name}  ({device.path})")
    try:
        async for event in device.async_read_loop():
            if event.type == ecodes.EV_KEY and event.code == hotkey_scancode:
                if event.value == 1:    # key down
                    on_key_down()
                elif event.value == 0:  # key up
                    on_key_up()
                # value == 2 is key-repeat — ignored by on_key_down's debounce
    except (OSError, Exception) as e:
        print(f"[whisper-dictate] Device lost: {device.path} ({e})")


async def main_async():
    keyboards = find_keyboards()

    if not keyboards:
        print("\n[whisper-dictate] ERROR: No keyboard devices found.")
        print("  You need to be in the 'input' group:")
        print("    sudo usermod -aG input $USER")
        print("  Then log out and log back in (or reboot).")
        print("  Then re-run this script.\n")
        sys.exit(1)

    print(f"[whisper-dictate] Found {len(keyboards)} keyboard device(s).")
    await asyncio.gather(*[monitor_device(kb) for kb in keyboards])


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Start ydotoold for text injection
    subprocess.Popen(["ydotoold"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.3)

    # Load model in background so the listener starts immediately
    model_thread = threading.Thread(target=load_model, daemon=False)
    model_thread.start()

    print("[whisper-dictate] evdev listener started (Ctrl-C to quit)...")
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[whisper-dictate] Stopped.")
