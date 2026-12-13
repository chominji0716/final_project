"""Sound effects synthesised from sine waves and saved as WAV (lecture 1: sine wave, WAV).

Each effect is a list of notes (frequency Hz, duration s). A note is a sum of a sine
and its octave, shaped by an attack/decay envelope so it does not click.
"""
import math
import struct
import wave
from pathlib import Path

SAMPLE_RATE = 22050
AMPLITUDE = 0.35          # of full scale, leaves headroom when harmonics add up
ATTACK = 0.01             # seconds

# note frequencies (equal temperament, A4 = 440 Hz)
C5, E5, G5, C6, A4, F4, D4 = 523.25, 659.25, 783.99, 1046.50, 440.00, 349.23, 293.66

EFFECTS = {
    "tick": [(880, 0.07)],                                  # last 10 seconds
    "hint": [(G5, 0.09), (C6, 0.14)],                       # a hint is revealed
    "correct": [(C5, 0.1), (E5, 0.1), (G5, 0.1), (C6, 0.3)],  # someone guessed it
    "wrong": [(A4, 0.15), (F4, 0.15), (D4, 0.35)],          # nobody guessed it
    "start": [(C5, 0.12), (G5, 0.12), (C6, 0.4)],           # a new phase starts
}


def synth(notes):
    samples = []
    for freq, dur in notes:
        n = int(SAMPLE_RATE * dur)
        for i in range(n):
            t = i / SAMPLE_RATE
            env = min(1.0, t / ATTACK) * math.exp(-4.0 * t / dur)   # fast attack, exp decay
            s = math.sin(2 * math.pi * freq * t) + 0.3 * math.sin(4 * math.pi * freq * t)
            samples.append(AMPLITUDE * env * s / 1.3)
    return samples


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)                 # 16-bit
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32767)) for s in samples))


def ensure_sounds(folder):
    """Create any missing effect WAV in `folder` (called at server start)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, notes in EFFECTS.items():
        path = folder / f"{name}.wav"
        if not path.exists():
            write_wav(path, synth(notes))


if __name__ == "__main__":
    ensure_sounds(Path(__file__).resolve().parent / "web" / "sounds")
