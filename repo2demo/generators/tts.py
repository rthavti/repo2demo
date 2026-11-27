"""Open-source text-to-speech with graceful fallback.

Engine order (``auto``): Piper (neural, best quality) → espeak-ng → ffmpeg's built-in
flite filter → macOS ``say`` → silence. Every engine's output is normalized through
ffmpeg to 22.05 kHz mono 16-bit WAV so the video pipeline sees one format.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
SAMPLE_RATE = 22050


def speakable(text: str) -> str:
    """Make technical prose friendlier for a TTS voice."""
    t = re.sub(r"https?://\S+", "", text)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = t.replace("&", " and ").replace("→", " then ").replace("->", " then ").replace("=>", " then ")
    t = re.sub(r"(?<=\w)\+(?=\w|\s)", " plus ", t)
    t = re.sub(r"(?<=\w)_(?=\w)", " ", t)
    t = re.sub(r"[*_#>]", "", t)
    t = re.sub(r"\be\.g\.", "for example", t)
    t = re.sub(r"\bi\.e\.", "that is", t)
    t = re.sub(r"\bvs\.?\b", "versus", t)
    t = re.sub(r"(\w)\.(js|ts|py|go|rs|md|json|yml|yaml|tsx|jsx)\b", r"\1 dot \2", t)
    t = re.sub(r"\bnpm\b", "N P M", t)
    t = re.sub(r"\bCLI\b", "C L I", t)
    t = re.sub(r"\bAPI\b", "A P I", t)
    t = re.sub(r"\bUI\b", "U I", t)
    t = re.sub(r"\bLLM\b", "L L M", t)
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t)  # camelCase -> camel Case
    t = re.sub(r"(?<=\w)_(?=\w)", " ", t)
    t = re.sub(r"[/\\|]", " ", t)
    t = re.sub(r"[()\[\]{}]", ", ", t)
    t = re.sub(r"\s*,\s*,+", ",", t)
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=None)
def _ffmpeg_has_flite() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10)
        return " flite " in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def available_engines() -> list[str]:
    engines = []
    if shutil.which("piper") and os.environ.get("PIPER_MODEL") and Path(os.environ["PIPER_MODEL"]).exists():
        engines.append("piper")
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        engines.append("espeak")
    if _ffmpeg_has_flite():
        engines.append("flite")
    if shutil.which("say"):
        engines.append("say")
    return engines


def pick_engine(preferred: str = "auto") -> str:
    engines = available_engines()
    if preferred not in ("auto", "") and preferred != "none":
        if preferred not in engines:
            log.warning("TTS engine %s not available (have: %s)", preferred, engines or "none")
        else:
            return preferred
    if preferred == "none":
        return "none"
    return engines[0] if engines else "none"


def _normalize(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-sample_fmt", "s16", str(dst)], check=True, timeout=120)


def synthesize(text: str, out_wav: Path, engine: str = "auto", voice: str = "") -> np.ndarray:
    """Render ``text`` to ``out_wav`` and return float32 samples in [-1, 1] (empty if engine is none)."""
    engine = pick_engine(engine)
    text = speakable(text)
    if engine == "none" or not text:
        return np.zeros(0, dtype=np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.wav"
        txt = Path(td) / "text.txt"
        txt.write_text(text)
        try:
            if engine == "piper":
                subprocess.run(["piper", "--model", os.environ["PIPER_MODEL"], "--output_file", str(raw)],
                               input=text, text=True, check=True, capture_output=True, timeout=300)
            elif engine == "espeak":
                exe = shutil.which("espeak-ng") or shutil.which("espeak")
                subprocess.run([exe, "-v", voice or "en-us", "-s", "160", "-p", "45", "-f", str(txt), "-w", str(raw)],
                               check=True, capture_output=True, timeout=300)
            elif engine == "flite":
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                                f"flite=textfile={txt}:voice={voice or 'slt'}", str(raw)],
                               check=True, capture_output=True, timeout=300)
            elif engine == "say":
                aiff = Path(td) / "raw.aiff"
                cmd = ["say", "-o", str(aiff), "-f", str(txt)] + (["-v", voice] if voice else [])
                subprocess.run(cmd, check=True, capture_output=True, timeout=300)
                raw = aiff
            _normalize(raw, out_wav)
        except (subprocess.SubprocessError, OSError) as e:
            log.warning("TTS (%s) failed: %s", engine, e)
            return np.zeros(0, dtype=np.float32)
    return read_wav(out_wav)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        frames = w.readframes(w.getnframes())
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return trim_silence(data)


def trim_silence(x: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    idx = np.where(np.abs(x) > thresh)[0]
    if idx.size == 0:
        return x
    return x[max(0, idx[0] - 200): idx[-1] + 2000]


def write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def ambient_music(seconds: float, rate: int = SAMPLE_RATE, seed: int = 7) -> np.ndarray:
    """Procedurally generated, royalty-free ambient pad (Am – F – C – G)."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]]
    bar = 4.0
    out = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for k in range(int(seconds // bar) + 1):
        start = int(k * bar * rate)
        end = min(n, int((k + 1) * bar * rate + rate))  # 1s overlap for smooth crossfade
        if start >= n:
            break
        seg_t = t[start:end] - t[start]
        env = np.minimum(1, seg_t / 1.2) * np.minimum(1, np.maximum(0, (bar + 1 - seg_t)) / 1.5)
        chord = chords[k % len(chords)]
        tone = np.zeros(end - start, dtype=np.float32)
        for f in chord:
            detune = 1 + rng.uniform(-0.002, 0.002)
            tone += np.sin(2 * np.pi * f * detune * seg_t) + 0.3 * np.sin(2 * np.pi * f * 2 * seg_t)
            tone += 0.5 * np.sin(2 * np.pi * (f / 2) * seg_t)
        out[start:end] += (tone * env).astype(np.float32)
    # gentle tremolo + normalisation
    out *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.25 * t)
    out /= max(1e-6, float(np.max(np.abs(out))))
    fade = int(min(2.0, seconds / 4) * rate)
    if fade:
        out[:fade] *= np.linspace(0, 1, fade)
        out[-fade:] *= np.linspace(1, 0, fade)
    return out.astype(np.float32)
