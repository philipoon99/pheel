#!/usr/bin/env python3
"""PHEEL: generate music that moves from one feeling to another.

No AI model, samples or music service: every note is composed by rules and
synthesised here. Needs Python 3.9+ and numpy. ffmpeg is optional (for MP3).

  python between_music.py --from "overwhelmed" --to "at peace"
  python between_music.py --from "tired" --to "hopeful" --blind

Writes two pieces with the same melody, instruments, length and loudness:
  journey   moves from the first feeling to the second
  matching  stays at the second feeling throughout
--blind names them blue/green at random and puts the answer in a key file.
"""
import argparse
import json
import random
import re
import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 44100


# ---------- 1. Feelings -> numbers ----------
@dataclass(frozen=True)
class Mood:
    valence: float  # 0 dark harmony    .. 1 warm harmony
    energy: float   # 0 slow and sparse .. 1 fast and busy
    warmth: float   # 0 bare            .. 1 full strings


# These values are artistic starting points. Tune them by ear.
MOODS = {
    "overwhelmed": Mood(0.10, 0.95, 0.15),
    "anxious":     Mood(0.12, 0.85, 0.10),
    "angry":       Mood(0.05, 1.00, 0.30),
    "scattered":   Mood(0.35, 0.90, 0.10),
    "unsure":      Mood(0.35, 0.50, 0.20),
    "sad":         Mood(0.10, 0.20, 0.45),
    "lonely":      Mood(0.15, 0.15, 0.10),
    "tired":       Mood(0.30, 0.10, 0.20),
    "nostalgic":   Mood(0.50, 0.30, 0.65),
    "calm":        Mood(0.90, 0.10, 0.70),
    "rested":      Mood(0.85, 0.20, 0.65),
    "focused":     Mood(0.70, 0.50, 0.35),
    "hopeful":     Mood(0.85, 0.45, 0.80),
    "confident":   Mood(0.90, 0.65, 0.80),
    "happy":       Mood(1.00, 0.70, 0.70),
    "excited":     Mood(0.90, 0.95, 0.60),
}
SYNONYMS = {
    "overwhelmed": "stressed stress swamped pressure burnt burnout",
    "anxious": "anxiety nervous worried worry afraid scared tense restless",
    "angry": "anger frustrated annoyed furious",
    "scattered": "distracted chaotic messy busy",
    "unsure": "uncertain confused doubt doubtful lost stuck",
    "sad": "down heartbroken heartbreak grief hurt low",
    "lonely": "alone isolated empty",
    "tired": "exhausted drained weary",
    "nostalgic": "nostalgia bittersweet wistful",
    "calm": "peace peaceful relaxed serene acceptance settled",
    "rested": "refreshed recharged",
    "focused": "clear clarity focus",
    "hopeful": "hope optimistic",
    "confident": "confidence strong brave proud",
    "happy": "happiness joy joyful content grateful",
    "excited": "excitement energised energized thrilled",
}
WORDS = {w: k for k, s in SYNONYMS.items() for w in s.split()}
WORDS.update({k: k for k in MOODS})


def read_mood(text):
    """Average every known feeling in the text. Simple word matching: it does
    not understand negation ("not calm"). An LLM can replace this later."""
    found = list(dict.fromkeys(
        WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS))
    if not found:
        raise SystemExit(f'No known feeling in "{text}". Try: {", ".join(MOODS)}')
    vals = np.mean([list(asdict(MOODS[f]).values()) for f in found], axis=0)
    return Mood(*(float(v) for v in vals)), found


# ---------- 1b. Listener: how someone likes music to sound ----------
# Personalisation changes the presentation of every bar equally. It never
# changes the feelings: the start and destination moods come only from A and B.
@dataclass(frozen=True)
class Listener:
    rhythm: float = 0.0   # 0..1 off-beat hi-hat and syncopated bass
    sparkle: float = 0.0  # 0..1 soft octave-up doubling of the melody
    tempo: float = 0.0    # BPM added to every bar
    strings: float = 0.0  # added to the strings' level
    touch: float = 1.0    # loudness of the piano accompaniment
    reverb: float = 0.28  # room level


# Judgement calls, like MOODS. Tune by ear and with testers' feedback.
AGE_STYLE = {
    "18-24": {"rhythm": 1.0, "sparkle": 1.0, "tempo": 8},
    "25-34": {"rhythm": 0.6, "sparkle": 0.6, "tempo": 5},
    "35-44": {"rhythm": 0.25, "sparkle": 0.25, "tempo": 2},
}
SOUND = {  # the listener's own answer to "How would you like it to sound?"
    "Calm and soothing": {"tempo": -6, "rhythm": -0.5, "touch": 0.8, "reverb": 0.38},
    "Balanced and atmospheric": {},
    "Energetic and uplifting": {"tempo": 8, "rhythm": 0.5, "sparkle": 0.3},
    "Deep and cinematic": {"tempo": -3, "strings": 0.15, "reverb": 0.42},
}
# Recorded as listening context only; it doesn't shape the music.
OCCUPATIONS = [
    "Finance or banking", "Law", "Medicine or healthcare", "Consulting",
    "Engineering or tech", "Sales or marketing", "Teaching", "Homemaker or carer",
    "Public service", "Retail or hospitality", "Trades or manual work",
    "Student", "Creative or arts", "Between jobs", "Retired",
]


def listener_for(age=None, sound=None):
    """Unknown or 'Prefer not to say' answers stay neutral."""
    s = asdict(Listener())
    for k, v in AGE_STYLE.get(age, {}).items():
        s[k] += v
    for k, v in SOUND.get(sound, {}).items():
        s[k] = v if k in ("touch", "reverb") else s[k] + v
    s["rhythm"] = min(1.0, max(0.0, s["rhythm"]))
    s["sparkle"] = min(1.0, max(0.0, s["sparkle"]))
    return Listener(**s)


def blend(a, b, position):
    """Stay with the first feeling, move gradually, then rest in the second."""
    x = min(1.0, max(0.0, (position - 0.22) / 0.56))
    x = x * x * (3 - 2 * x)
    return Mood(*(p + (q - p) * x
                  for p, q in zip(asdict(a).values(), asdict(b).values())))


# ---------- 2. Composition ----------
# Everything uses the white notes (A minor / C major), so harmony can brighten
# without a key change. Each chord: bass note, then upper notes (MIDI).
TENSE = [(45, 57, 60, 64, 71), (41, 53, 59, 62, 69),
         (38, 57, 59, 62, 65), (40, 53, 59, 64, 69)]
MIXED = [(45, 57, 60, 64, 67), (41, 57, 60, 64, 65),
         (36, 55, 60, 64, 67), (43, 55, 59, 62, 67)]
WARM = [(36, 55, 62, 64, 67), (41, 57, 60, 64, 67),
        (45, 55, 60, 64, 67), (43, 55, 60, 62, 69)]
# Eight-bar melody: (beat, MIDI note, length in beats) for each bar.
MELODY = [
    [(0, 76, 2), (2, 74, 1), (3, 72, 1)], [(0, 69, 3)],
    [(0, 72, 1.5), (1.5, 74, 0.5), (2, 76, 2)], [(0, 74, 3)],
    [(0, 76, 1.5), (1.5, 79, 0.5), (2, 81, 2)], [(0, 79, 2), (2, 76, 2)],
    [(0, 74, 1), (1, 72, 1), (2, 69, 2)], [(0, 72, 3)],
]
# The order in which the 16 slots of a bar fill up as energy rises.
SLOT_RANK = [0, 12, 6, 13, 2, 10, 4, 14, 1, 11, 7, 15, 3, 9, 5, 8]
ARPEGGIO = [0, 2, 1, 3, 2, 1, 3, 2, 0, 3, 1, 2, 3, 1, 2, 3]


def compose(start, end, seconds, seed, listener=Listener()):
    rng = random.Random(seed)
    L = listener
    notes, sections = [], []  # note: (instrument, time, midi, length, vol, pan)
    t, bar, ring, resting = 0.0, 0, 9.0, False
    while True:
        m = blend(start, end, t / (seconds - ring))
        beat = 60 / max(45, 58 + 56 * m.energy + L.tempo)
        if t + 4 * beat > seconds - ring:
            break
        bank = TENSE if m.valence < 0.36 else MIXED if m.valence < 0.68 else WARM
        bass, *upper = bank[bar % 4]
        sections.append({"time": round(t, 1), "bpm": round(60 / beat),
                         "harmony": "tense" if bank is TENSE else
                         "mixed" if bank is MIXED else "warm",
                         "energy": round(m.energy, 2),
                         "strings": round(m.warmth, 2)})
        human = lambda amount=0.008: rng.uniform(0, amount)

        notes.append(("piano", t + human(), bass, 4 * beat, 0.50, -0.15))
        if m.energy > 0.7:  # insistent low pulse
            for b in (1, 2, 3):
                notes.append(("piano", t + b * beat + human(), bass, beat,
                              0.30 * m.energy, -0.15))
        if L.rhythm > 0.2:  # light off-beat percussion and a syncopated bass
            for step in range(8):  # push, quieter in calm passages
                off = step % 2
                notes.append(("hat", t + step * beat / 2 + human(0.004), 0, 0.1,
                              L.rhythm * (0.05 + 0.07 * m.energy) * (1 if off else 0.6),
                              0.3 if off else -0.3))
            notes.append(("piano", t + 1.5 * beat + human(), bass, beat,
                          0.22 * L.rhythm, -0.15))
        slots = 3 + 13 * m.energy
        for slot in range(16):
            level = min(1.0, slots - SLOT_RANK[slot])  # new notes fade in
            if level <= 0.05:
                continue
            accent = 1.0 if slot % 4 == 0 else 0.75
            notes.append(("piano", t + slot * beat / 4 + human(),
                          upper[ARPEGGIO[slot]], beat * (2.5 - 1.7 * m.energy),
                          (0.24 + 0.12 * m.energy) * accent * level * L.touch
                          * rng.uniform(0.85, 1.1),
                          0.25 * (ARPEGGIO[slot] - 1.5) / 1.5))
        if bar % 8 == 0:  # the melody rests once, mid-piece, never at the end
            resting = 0.42 <= t / seconds < 0.52
        if bar >= 4 and not resting:
            for b, midi, length in MELODY[bar % 8]:
                start_at = t + b * beat + human(0.015)
                notes.append(("piano", start_at, midi, length * beat * 1.2,
                              0.55 * rng.uniform(0.92, 1.05), 0.1))
                if L.sparkle > 0.4:  # brighter: a soft octave-up sparkle
                    notes.append(("piano", start_at, midi + 12,
                                  length * beat * 0.6, 0.18 * L.sparkle, 0.35))
        for i, midi in enumerate(upper):
            notes.append(("strings", t, midi, 4 * beat + 0.9,
                          0.02 + 0.13 * min(1.0, m.warmth + L.strings),
                          -0.5 + i / 3))
        if m.warmth > 0.4:
            notes.append(("strings", t, bass + 12, 4 * beat + 0.9,
                          0.13 * m.warmth, 0.0))
        t += 4 * beat
        bar += 1

    final = (36, 55, 60, 64, 67, 74) if end.valence >= 0.5 else (45, 57, 60, 64, 69)
    for i, midi in enumerate(final):
        notes.append(("piano", t + 0.09 * i, midi, 8, 0.42, -0.2 + 0.08 * i))
        notes.append(("strings", t, midi, 6, 0.03 + 0.10 * end.warmth,
                      -0.5 + 0.2 * i))
    return notes, sections


# ---------- 3. Sound ----------
def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


@lru_cache(maxsize=None)
def piano_tone(midi, hardness):
    """Struck string: higher partials are quieter and die away sooner."""
    f = hz(midi)
    t = np.arange(int(SR * 7)) / SR
    out = np.zeros_like(t)
    rolloff = 2.1 - 0.18 * hardness
    for n in range(1, 13):
        fn = f * n * np.sqrt(1 + 0.0004 * n * n)
        if fn > 9000:
            break
        decay = (0.45 + f / 700) * (1 + 0.35 * (n - 1))
        for detune in (0.9996, 1.0005):  # paired strings
            out += 0.5 * n ** -rolloff * np.sin(
                2 * np.pi * fn * detune * t + n) * np.exp(-decay * t)
    out *= np.minimum(1, t / 0.004)
    return (out / np.max(np.abs(out))).astype(np.float32)


@lru_cache(maxsize=None)
def string_tone(midi):
    """Three slightly detuned players with gentle vibrato."""
    f = hz(midi)
    t = np.arange(int(SR * 9)) / SR
    out = np.zeros_like(t)
    for k, detune in enumerate((0.9975, 1.0, 1.0028)):
        phase = 2 * np.pi * f * detune * t + 0.0025 * f / 5 * np.sin(
            2 * np.pi * (4.6 + 0.3 * k) * t + k)
        for n in range(1, 11):
            if f * n > 5000:
                break
            out += n ** -1.5 * np.sin(n * phase + k * n)
    return (out / np.max(np.abs(out))).astype(np.float32)


@lru_cache(maxsize=None)
def hat_tone():
    """Soft closed hi-hat: a short burst of bright noise."""
    t = np.arange(int(SR * 0.12)) / SR
    noise = np.diff(np.random.default_rng(0).standard_normal(len(t) + 1))
    out = noise * np.exp(-45 * t)
    return (out / np.max(np.abs(out))).astype(np.float32)


def render(notes, seconds, seed, reverb=0.28):
    total = int(SR * seconds)
    mix = np.zeros((2, total), dtype=np.float32)
    for kind, start, midi, length, volume, pan in notes:
        if kind == "piano":
            tone = piano_tone(midi, min(4, int(volume * 6)))
            n = min(len(tone), int(SR * (length + 0.5)))
            env = np.ones(n, dtype=np.float32)
            release = min(n, int(SR * 0.5))
            env[-release:] = np.linspace(1, 0, release) ** 2
        elif kind == "hat":
            tone = hat_tone()
            n = len(tone)
            env = np.ones(n, dtype=np.float32)
        else:
            tone = string_tone(midi)
            n = min(len(tone), int(SR * length))
            env = np.ones(n, dtype=np.float32)
            edge = min(n // 2, int(SR * 0.9))
            curve = np.sin(np.linspace(0, np.pi / 2, edge))
            env[:edge], env[-edge:] = curve, curve[::-1]
        i = int(start * SR)
        n = min(n, total - i)
        if n <= 0:
            continue
        sound = tone[:n] * env[:n] * volume
        angle = (pan + 1) * np.pi / 4
        mix[0, i:i + n] += sound * np.cos(angle)
        mix[1, i:i + n] += sound * np.sin(angle)

    # Room: convolve with softly filtered, decaying noise.
    rng = np.random.default_rng(seed)
    size = int(SR * 2.8)
    decay = np.exp(-np.arange(size) / SR * 2.3)
    fft = 2 ** int(np.ceil(np.log2(total + size)))
    for ch in range(2):
        room = np.convolve(rng.standard_normal(size), np.ones(14) / 14, "same") * decay
        room /= np.sqrt(np.sum(room ** 2))
        wet = np.fft.irfft(np.fft.rfft(mix[ch], fft) * np.fft.rfft(room, fft), fft)
        mix[ch] += reverb * wet[:total].astype(np.float32)

    # Same average level for every piece, so loudness can't sway a listener.
    mix *= 0.09 / np.sqrt(np.mean(mix ** 2))
    knee = 0.6  # leave normal levels alone and round off only the peaks
    over = np.abs(mix) > knee
    mix[over] = np.sign(mix[over]) * (
        knee + 0.35 * np.tanh((np.abs(mix[over]) - knee) / 0.35))
    fade = int(SR * 3)
    mix[:, -fade:] *= np.linspace(1, 0, fade) ** 1.5
    return mix


def save(path, audio):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((audio.T * 32767).astype("<i2").tobytes())
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                        "-b:a", "192k", str(path.with_suffix(".mp3"))], check=True)


# ---------- 4. Command line ----------
def main():
    p = argparse.ArgumentParser(description="Music that moves between two feelings")
    p.add_argument("--from", dest="start", required=True, help="current feeling")
    p.add_argument("--to", dest="end", required=True, help="desired feeling")
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--seed", type=int, default=1, help="varies the performance")
    p.add_argument("--blind", action="store_true", help="hide which song is which")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--age", help="age group, e.g. 18-24 (younger: livelier)")
    p.add_argument("--sound", choices=list(SOUND), help="how it should sound")
    p.add_argument("--occupation", help="recorded in key.json only")
    a = p.parse_args()
    if not 60 <= a.seconds <= 600:
        p.error("--seconds must be between 60 and 600")

    start, heard_start = read_mood(a.start)
    end, heard_end = read_mood(a.end)
    # Same settings for both songs, so only the path from A to B differs.
    listener = listener_for(a.age, a.sound)
    a.out.mkdir(parents=True, exist_ok=True)
    names = ["journey", "matching"]
    if a.blind:
        names = random.sample(["blue", "green"], 2)
    info = {"from": heard_start, "to": heard_end, "seed": a.seed,
            "journey_file": names[0], "matching_file": names[1],
            "age": a.age, "occupation": a.occupation, "sound": a.sound,
            "listener": asdict(listener)}
    for role, name, first in (("journey", names[0], start),
                              ("matching", names[1], end)):
        notes, sections = compose(first, end, a.seconds, a.seed, listener)
        save(a.out / f"{name}.wav",
             render(notes, a.seconds, a.seed, listener.reverb))
        info[f"{role}_sections"] = sections
        print(f"Saved {name}")
    (a.out / "key.json").write_text(json.dumps(info, indent=2))
    print(f"Heard: {', '.join(heard_start)} -> {', '.join(heard_end)}")


if __name__ == "__main__":
    main()
