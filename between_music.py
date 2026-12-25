#!/usr/bin/env python3
"""PHEEL: generate music that moves from one feeling to another.

No AI model, samples or music service: every note is composed by rules and
synthesised here (piano and strings with a band of drums, bass, organ,
electric piano and guitar). Needs Python 3.9+ and numpy. ffmpeg is optional (for MP3).

  python between_music.py --from "overwhelmed" --to "at peace"
  python between_music.py --from "tired" --to "hopeful" --blind

Writes two pieces with the same key, melodies, instruments, length and loudness:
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
    rhythm: float = 0.0   # 0..1 louder hi-hat, chord stabs and syncopated bass
    sparkle: float = 0.0  # 0..1 soft octave-up doubling of the melody
    tempo: float = 0.0    # BPM added to every bar
    strings: float = 0.0  # added to the strings' level
    touch: float = 1.0    # loudness of the piano accompaniment
    reverb: float = 0.28  # room level
    drums: float = 1.0    # loudness of each band instrument
    bass: float = 1.0
    organ: float = 1.0
    epiano: float = 1.0
    guitar: float = 1.0


# Judgement calls, like MOODS. Tune by ear and with testers' feedback.
AGE_STYLE = {
    "18-24": {"rhythm": 1.0, "sparkle": 1.0, "tempo": 8},
    "25-34": {"rhythm": 0.6, "sparkle": 0.6, "tempo": 5},
    "35-44": {"rhythm": 0.25, "sparkle": 0.25, "tempo": 2},
}
SOUND = {  # the listener's own answer to "How would you like it to sound?"
    "Calm and soothing": {"tempo": -6, "rhythm": -0.5, "touch": 0.8, "reverb": 0.38,
                         "drums": 0.5, "bass": 0.8},
    "Balanced and atmospheric": {},
    "Energetic and uplifting": {"tempo": 8, "rhythm": 0.5, "sparkle": 0.3,
                                "drums": 1.3, "bass": 1.15},
    "Deep and cinematic": {"tempo": -3, "strings": 0.15, "reverb": 0.42,
                           "drums": 0.8, "organ": 1.5, "epiano": 0.8},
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
        s[k] = s[k] + v if k in ("rhythm", "sparkle", "tempo", "strings") else v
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
# Harmony and melody are written in steps of the C major scale (step 0 = C4;
# the same notes give A minor) and then moved to the song's key. Each song's
# plan (key, progressions, melodies, accompaniment shapes) comes from its seed
# alone, so a journey and its matching song share it: the mood path only
# decides which parts of the plan sound, and when.
SCALE = [0, 2, 4, 5, 7, 9, 11]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def clamp(x, lo=0.0, hi=1.0):
    return min(hi, max(lo, x))


def step_midi(step, key):
    return 60 + key + 12 * (step // 7) + SCALE[step % 7]


# A chord is (root step, colour): "" triad, "7" seventh, "9" added ninth,
# "s2"/"s4" suspended. Lengths differ, so the harmony doesn't always loop in 4s.
TENSE = [
    [(5, "9"), (3, "7"), (6, ""), (2, "")],                      # Am9 Fmaj7 Bdim Em
    [(5, ""), (1, "7"), (2, "s4"), (5, "9")],                    # Am Dm7 Esus4 Am9
    [(5, "9"), (5, "s2"), (3, "7"), (3, ""), (1, "7"), (2, "")],  # six bars
    [(5, ""), (4, ""), (3, "7"), (2, "s4"), (2, "")],            # five bars
    [(1, "7"), (2, ""), (5, "9")],                               # three bars
]
MIXED = [
    [(5, ""), (3, ""), (0, ""), (4, "")],                        # Am F C G
    [(3, "7"), (4, ""), (5, ""), (2, "")],                       # Fmaj7 G Am Em
    [(1, "7"), (3, ""), (0, ""), (4, ""), (5, ""), (4, "s4")],
    [(5, "7"), (1, "7"), (4, ""), (0, "9")],                     # Am7 Dm7 G Cadd9
    [(3, "9"), (0, ""), (4, "s4"), (4, ""), (5, "")],
]
WARM = [
    [(0, "9"), (4, ""), (5, ""), (3, "7")],                      # I V vi IV
    [(0, ""), (3, "7"), (0, "9"), (4, "s4")],                    # I IV I Vsus
    [(0, "9"), (5, "7"), (1, "7"), (4, "")],                     # I vi ii V
    [(0, ""), (2, ""), (3, "7"), (0, ""), (1, "7"), (4, "")],
    [(3, "9"), (4, ""), (0, "")],                                # IV V I
]
BANKS = {"tense": TENSE, "mixed": MIXED, "warm": WARM}

# Melody rhythms, as (beat, length in beats) within a 4/4 bar.
BUSY = [
    [(0, 2), (2, 1), (3, 1)],
    [(0, 1.5), (1.5, 0.5), (2, 2)],
    [(0, 1), (1, 1), (2, 2)],
    [(0.5, 1.5), (2, 1), (3, 1)],
    [(0, 1), (1, 0.5), (1.5, 0.5), (2, 1), (3, 1)],
    [(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)],
]
LONG = [[(0, 3)], [(0, 2), (2, 2)], [(0, 4)], [(0, 1), (1, 3)]]
VARIANTS = ["passing", "lift", "pickup"]

# Accompaniment shapes: indexes into the four upper chord notes (-1 = bass
# an octave up). Comping lists the beats of the chord stabs.
SLOT_RANK = [0, 12, 6, 13, 2, 10, 4, 14, 1, 11, 7, 15, 3, 9, 5, 8]
ARP_SHAPES = [
    [0, 2, 1, 3, 2, 1, 3, 2, 0, 3, 1, 2, 3, 1, 2, 3],
    [0, 1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3, 2, 3, 1, 2],
    [0, 2, 1, 2, 0, 2, 1, 2, 0, 3, 1, 3, 0, 2, 1, 2],
    [0, 3, 2, 3, 1, 3, 2, 3, 0, 3, 2, 3, 1, 3, 2, 3],
]
BROKEN = [[-1, 0, 1, 2, 3, 2, 1, 0], [-1, 1, 2, 1, 3, 1, 2, 1],
          [-1, 2, 0, 3, -1, 2, 1, 3]]
COMPING = [[0, 1.5, 2.5, 3.5], [0.5, 1.5, 2, 3.5], [0, 0.75, 2, 2.75, 3.5]]


def chord_steps(root, colour):
    third = {"s2": 1, "s4": 3}.get(colour, 2)
    steps = [root, root + third, root + 4]
    if colour == "7":
        steps.append(root + 6)
    if colour == "9":
        steps.append(root + 8)
    return steps


def chord_name(root, colour, key):
    rel = [(step_midi(s, 0) - step_midi(root, 0)) % 12
           for s in chord_steps(root, colour)]
    name = NOTE_NAMES[(SCALE[root % 7] + key) % 12]
    if colour in ("s2", "s4"):
        return name + ("sus2" if colour == "s2" else "sus4")
    quality = "dim" if 6 in rel else "m" if 3 in rel else ""
    if colour == "7":
        return name + quality + ("maj7" if 11 in rel else "7")
    return name + quality + ("add9" if colour == "9" else "")


def bass_note(root, key):
    return 36 + (SCALE[root % 7] + key) % 12


def voice(steps, key, anchor, count=4):
    """Close voicing whose lowest note sits nearest the anchor, so chords move
    smoothly from one to the next."""
    pcs = {(SCALE[s % 7] + key) % 12 for s in steps}
    pool = [m for m in range(50, 86) if m % 12 in pcs]
    i = min(range(len(pool)), key=lambda j: abs(pool[j] - anchor))
    i = min(i, len(pool) - count)
    return pool[i:i + count]


def snap(step, chord):
    """Move a strong-beat melody note to the nearest tone of the chord."""
    tones = {s % 7 for s in chord}
    for d in (0, -1, 1, -2, 2):
        if (step + d) % 7 in tones:
            return step + d
    return step


def make_phrase(plan, low, high):
    """Eight bars: a motif, the motif moved (sequence), a climb to a climax,
    then a falling answer that comes home."""
    def bar(rhythm, start, moves):
        notes, s = [], start
        for (beat, length), move in zip(rhythm, moves):
            s = min(high, max(low, s + move))
            notes.append((beat, s, length))
        return notes

    def moves(n, first=0, falling=False):
        pool = [-1, -1, -2, 1, -1] if falling else [-2, -1, -1, 1, 1, 2, 3, -3]
        return [first] + [plan.choice(pool) for _ in range(n - 1)]

    ra, rb, rc, rd = (plan.choice(BUSY), plan.choice(LONG),
                      plan.choice(BUSY), plan.choice(BUSY))
    ma, s0 = moves(len(ra)), plan.randint(low + 2, low + 4)
    b1 = bar(ra, s0, ma)
    b2 = bar(rb, b1[-1][1], moves(len(rb), plan.choice([-2, -1, 1, 2])))
    b3 = bar(ra, s0 + plan.choice([-1, 1, 2]), ma)
    r4 = plan.choice(LONG)
    b4 = bar(r4, b3[-1][1], moves(len(r4), plan.choice([-2, -1, 1])))
    b5 = bar(ra, s0 + plan.choice([2, 3, 4]), ma)
    b6 = bar(rc, b5[-1][1], moves(len(rc), -1, falling=True))
    b7 = bar(rd, b6[-1][1], moves(len(rd), -1, falling=True))
    last = b7[-1][1]
    home = min((s for s in range(low, high + 1) if s % 7 in (0, 2)),
               key=lambda s: abs(s - last))
    return [b1, b2, b3, b4, b5, b6, b7, [(0, home, 3)]]


def vary(phrase, kind, high):
    """A variation for a repeat of the main melody."""
    out = [list(b) for b in phrase]
    if kind == "passing":  # fill leaps of a third with a passing note
        for n, b in enumerate(out[:7]):
            new = []
            for i, (beat, s, length) in enumerate(b):
                nxt = b[i + 1][1] if i + 1 < len(b) else None
                if nxt is not None and abs(nxt - s) == 2 and length >= 1:
                    new += [(beat, s, length - 0.5),
                            (beat + length - 0.5, (s + nxt) // 2, 0.5)]
                else:
                    new.append((beat, s, length))
            out[n] = new
    elif kind == "lift":  # the climax reaches higher
        for n in (4, 5):
            out[n] = [(beat, min(high + 2, s + 2), length)
                      for beat, s, length in out[n]]
    elif kind == "pickup":  # lead into the next bar after long notes
        for n in (1, 3, 5):
            beat, s, length = out[n][-1]
            target = out[n + 1][0][1]
            if beat + length <= 3:
                out[n].append((3, target + (1 if s > target else -1), 1))
    return out


def plan_song(seed):
    """Everything about the song that doesn't depend on the mood."""
    plan = random.Random(f"pheel-plan-{seed}")
    key = plan.randrange(-4, 6)
    melody = make_phrase(plan, 4, 12)
    return {
        "key": key,
        "key_name": f"{NOTE_NAMES[key % 12]} major / {NOTE_NAMES[(key + 9) % 12]} minor",
        # [main, development, alternate] progression for each harmony bank;
        # repeats of the main melody alternate between main and alternate.
        "progressions": {b: plan.sample(range(len(p)), 3) for b, p in BANKS.items()},
        "melody": {v: vary(melody, v, 12) for v in ["plain", *VARIANTS]},
        "variations": ["plain", *plan.sample(VARIANTS, len(VARIANTS))],
        "melody_b": make_phrase(plan, 2, 9),  # lower, for the development
        "arp": plan.sample(ARP_SHAPES, 2),
        "broken": plan.sample(BROKEN, 2),
        "comping": plan.choice(COMPING),
    }


# The band around the piano and strings. BAND_VOLUME balances the parts against
# them; Listener scales each part for the whole song. Tune by ear.
BAND_VOLUME = {"drums": 1.93, "bass": 0.61, "organ": 0.91, "epiano": 0.84,
               "guitar": 4.35}
LEAD = {"dev": "guitar", "return": "epiano"}  # who plays the tune; else piano
LEAD_VOLUME = {"piano": 0.55, "guitar": 2.35, "epiano": 0.78}


def band_notes(bars, seed, L):
    """Drums and bass throughout; electric piano chords in the first part, organ
    in the development, picked guitar in the return. Each part follows the
    bar's chord and energy, so the band thins out or builds with the mood."""
    rng = random.Random(f"pheel-band-{seed}")  # leaves the piano's timing alone
    notes = []

    def play(part, name, b, pos, midi, length, vol, pan, late=0.006):
        notes.append((name, b["t"] + pos * b["beat"] + rng.uniform(0, late), midi,
                      length, vol * BAND_VOLUME[part] * getattr(L, part), pan))

    for i, b in enumerate(bars):
        beat, e, chord, root = b["beat"], b["e"], b["chord"], b["bass"]
        after = bars[i + 1] if i + 1 < len(bars) else b

        if i >= 2 and b["kind"] != "rest":
            def hit(name, pos, vol, pan=0.0):
                play("drums", name, b, pos, 0, 0, vol * rng.uniform(0.88, 1.05), pan)
            hit("kick", 0, 0.5 + 0.4 * e)
            if e > 0.3:
                hit("kick", 2, 0.3 + 0.4 * e)
                hit("snare", 1, 0.45 * e)
                hit("snare", 3, 0.5 * e)
            if e > 0.7:
                hit("kick", 2.5, 0.45 * e)
            step = 0.5 if e > 0.4 else 1
            for k in range(int(4 / step)):
                hit("hat", k * step, (0.08 + 0.16 * e) * (1 + 0.5 * L.rhythm)
                    * (1 if k % 2 else 0.7), 0.3)
            if after["kind"] != b["kind"] and e > 0.2:  # fill into the next section
                for k in range(4):
                    hit("tom", 3 + k / 4, (0.3 + 0.35 * e) * (0.6 + 0.13 * k),
                        -0.3 + 0.2 * k)

        if i >= 2:
            tones = {m % 12 for m in chord}
            fifth = next((m for m in range(root + 5, root + 9) if m % 12 in tones), root)
            line = [(0, root, 3.5)]
            if e > 0.3:
                line = [(0, root, 1.4), (1.5, root, 0.5), (2, fifth, 1.4),
                        (3.5, after["bass"], 0.5)]
            if e > 0.7:
                line = [(k / 2, m, 0.45) for k, m in enumerate(
                    [root, root, root + 12, root, fifth, fifth, root, after["bass"]])]
            for pos, midi, length in line:
                play("bass", "bass", b, pos, midi, length * beat, 0.8, 0.0)

        if b["kind"] == "A" and b["section"] == "main":  # between the piano's beats
            hits = [0.5, 1.5, 2.75] if e > 0.6 else [0.5, 2.5] if e > 0.3 else [1]
            for pos in hits:
                for midi in chord[1:]:
                    play("epiano", "epiano", b, pos, midi,
                         (0.9 if e > 0.6 else 2.2) * beat, 0.4, 0.4, late=0.03)
        elif b["section"] == "dev":
            for k, midi in enumerate(chord):
                play("organ", "organ", b, 0, midi, 4 * beat + 0.15, 0.3,
                     -0.35 + 0.15 * k, late=0)
        elif b["section"] == "return":  # finger-picked chord
            order = [0, 2, 1, 3, 2, 1, 3, 2] if e > 0.35 else [0, 1, 2, 3]
            for k, idx in enumerate(order):
                play("guitar", "guitar", b, k * 4 / len(order), chord[idx],
                     2.5 * beat, 0.5 * rng.uniform(0.8, 1), -0.4, late=0.01)
    return notes


def compose(start, end, seconds, seed, listener=Listener()):
    """Form: intro (4 bars, no melody) -> main melody, varied on each repeat
    -> from 40% of the piece a development (4 bars' rest, a second melody on
    guitar and strings, other progressions and shapes) -> the main melody
    returns on electric piano with high strings -> a half cadence and a final
    chord. band_notes adds the drums, bass, organ, electric piano and guitar."""
    rng = random.Random(seed)  # performance only: timing and touch
    P, L = plan_song(seed), listener
    key = P["key"]
    notes, sections = [], []  # note: (instrument, time, midi, length, vol, pan)
    bars = []  # what the band needs to know about each bar
    t, bar, ring, anchor = 0.0, 0, 9.0, 55
    kind, phrase_start, phrase_end = "intro", 0, 4
    a_count, dev_done, variation = 0, False, "plain"
    section = "main"
    while True:
        limit = seconds - ring
        m = blend(start, end, t / limit)
        beat = 60 / max(45, 58 + 56 * m.energy + L.tempo)
        if t + 4 * beat > limit:
            break
        last = t + 8 * beat > limit
        penult = not last and t + 12 * beat > limit
        e = m.energy

        # Form: which phrase plays now.
        if bar >= phrase_end:
            if dev_done or t / seconds < 0.40:
                kind, length = "A", 8
                variation = P["variations"][a_count % len(P["variations"])]
                a_count += 1
            elif kind != "rest":
                kind, length = "rest", 4
            else:
                kind, length, dev_done = "B", 8, True
            phrase_start, phrase_end = bar, bar + length
            section = "dev" if kind in ("rest", "B") else "return" if dev_done else "main"
        dev = int(section == "dev")
        which = 1 if dev else 2 if kind == "A" and a_count % 2 == 0 else 0

        # Harmony: the mood picks the bank, the plan the progression.
        bank = "tense" if m.valence < 0.36 else "mixed" if m.valence < 0.68 else "warm"
        prog = BANKS[bank][P["progressions"][bank][which]]
        root, colour = prog[(bar - phrase_start) % len(prog)]  # restarts each phrase
        if last:  # half cadence; the final chord resolves it
            root, colour = (4, "") if end.valence >= 0.5 else (2, "")
        chord = chord_steps(root, colour)
        bass = bass_note(root, key)
        upper = voice(chord, key, anchor)
        anchor = min(62, max(53, upper[0]))
        sections.append({"time": round(t, 1), "bpm": round(60 / beat),
                         "section": kind, "chord": chord_name(root, colour, key),
                         "harmony": bank, "energy": round(e, 2),
                         "strings": round(m.warmth, 2)})
        bars.append({"t": t, "beat": beat, "e": e, "chord": upper, "bass": bass,
                     "kind": kind, "section": section})
        human = lambda amount=0.008: rng.uniform(0, amount)

        notes.append(("piano", t + human(), bass, 4 * beat, 0.50, -0.15))
        if e > 0.7:  # insistent low pulse
            for b in (1, 2, 3):
                notes.append(("piano", t + b * beat + human(), bass, beat,
                              0.30 * e, -0.15))
        if L.rhythm > 0.2 and bar >= 2 and not last:
            notes.append(("piano", t + 1.5 * beat + human(), bass, beat,
                          0.22 * L.rhythm, -0.15))

        # Accompaniment: patterns cross-fade as energy rises, from sustained
        # chords through broken chords to arpeggios, plus comping if rhythmic.
        touch = L.touch * (0.65 if last else 1.0)
        w_pad = clamp((0.4 - e) / 0.3)
        w_broken = clamp(1 - abs(e - 0.45) / 0.3)
        w_arp = clamp((e - 0.35) / 0.3)
        w_comp = L.rhythm * clamp((e - 0.45) / 0.3)
        if w_pad > 0.05:
            for i, midi in enumerate(upper):  # rolled chord and a small answer
                notes.append(("piano", t + 0.03 * i + human(), midi, 4 * beat,
                              0.20 * w_pad * touch * rng.uniform(0.9, 1.05),
                              0.25 * (i - 1.5) / 1.5))
            notes.append(("piano", t + 2.5 * beat + human(), upper[2], 1.5 * beat,
                          0.14 * w_pad * touch, 0.1))
            notes.append(("piano", t + 3 * beat + human(), upper[1], beat,
                          0.12 * w_pad * touch, -0.1))
        if w_broken > 0.05:
            for k, idx in enumerate(P["broken"][dev]):
                midi = bass + 12 if idx < 0 else upper[idx]
                notes.append(("piano", t + k * beat / 2 + human(), midi, 1.2 * beat,
                              (0.18 + 0.05 * e) * w_broken * touch
                              * (1.0 if k % 2 == 0 else 0.8) * rng.uniform(0.85, 1.1),
                              0.2 * (idx - 1.5) / 1.5))
        if w_arp > 0.05:
            shape, slots = P["arp"][dev], 3 + 13 * e
            for slot in range(16):
                level = min(1.0, slots - SLOT_RANK[slot])  # new notes fade in
                if level <= 0.05:
                    continue
                accent = 1.0 if slot % 4 == 0 else 0.75
                notes.append(("piano", t + slot * beat / 4 + human(),
                              upper[shape[slot]], beat * (2.5 - 1.7 * e),
                              (0.24 + 0.12 * e) * accent * level * w_arp * touch
                              * rng.uniform(0.85, 1.1),
                              0.25 * (shape[slot] - 1.5) / 1.5))
        if w_comp > 0.05:
            for pos in P["comping"]:
                for i, midi in enumerate(upper[1:]):
                    notes.append(("piano", t + pos * beat + human(0.004), midi,
                                  0.45 * beat, 0.13 * w_comp * touch
                                  * (1.15 if pos % 1 else 1.0), 0.2 * (i - 1)))

        # Melody. The end always closes with the main melody's answer phrase.
        line = None
        if (last or penult) and kind != "intro":
            v = variation if kind == "A" else "plain"
            line = P["melody"][v][7 if last else 6]
        elif kind == "A":
            line = P["melody"][variation][bar - phrase_start]
        elif kind == "B":
            line = P["melody_b"][bar - phrase_start]
        for b, step, length in line or []:
            if b in (0, 2) and length >= 1:
                step = snap(step, chord)
            midi = step_midi(step, key)
            start_at = t + b * beat + human(0.015)
            # The tune passes from piano to guitar, then to electric piano.
            lead = LEAD.get(section, "piano")
            notes.append((lead, start_at, midi, length * beat * 1.2,
                          LEAD_VOLUME[lead] * rng.uniform(0.92, 1.05), 0.1))
            if L.sparkle > 0.4:  # brighter: a soft octave-up sparkle
                notes.append(("piano", start_at, midi + 12,
                              length * beat * 0.6, 0.18 * L.sparkle, 0.35))
            if kind == "B" and not (last or penult) and length >= 1:
                notes.append(("strings", start_at, midi - 12, length * beat + 0.6,
                              0.05 + 0.08 * m.warmth, -0.1))

        # Strings: fade in over the intro; high strings join for the return.
        fade_in = min(1.0, (bar + 1) / 4)
        for i, midi in enumerate(upper):
            notes.append(("strings", t, midi, 4 * beat + 0.9,
                          (0.02 + 0.13 * min(1.0, m.warmth + L.strings)) * fade_in,
                          -0.5 + i / 3))
        if m.warmth > 0.4:
            notes.append(("strings", t, bass + 12, 4 * beat + 0.9,
                          0.13 * m.warmth * fade_in, 0.0))
        if section == "return":
            for i, midi in enumerate(upper[2:]):
                notes.append(("strings", t, midi + 12, 4 * beat + 0.9,
                              0.03 + 0.05 * m.warmth, -0.4 + 0.8 * i))
        t += 4 * beat
        bar += 1

    root, colour = (0, "9") if end.valence >= 0.5 else (5, "")
    final = (bass_note(root, key), *voice(chord_steps(root, colour), key, 55, 5))
    for i, midi in enumerate(final):
        notes.append(("piano", t + 0.09 * i, midi, 8, 0.42, -0.2 + 0.08 * i))
        notes.append(("strings", t, midi, 6, 0.03 + 0.10 * end.warmth,
                      -0.5 + 0.2 * i))
    return notes + band_notes(bars, seed, L), sections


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


def norm(x):
    return (x / np.max(np.abs(x))).astype(np.float32)


def secs(length):
    return np.arange(int(SR * length)) / SR


def noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


@lru_cache(maxsize=None)
def drum_tone(name):
    if name == "kick":  # a sine whose pitch drops quickly
        t = secs(0.4)
        return norm(np.sin(2 * np.pi * (48 * t + 90 / 30 * (1 - np.exp(-30 * t))))
                    * np.exp(-9 * t))
    if name == "snare":  # soft, brush-like: a short body plus noise
        t = secs(0.25)
        return norm(0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-28 * t)
                    + 0.35 * noise(len(t), 1) * np.exp(-20 * t))
    if name == "tom":
        t = secs(0.5)
        return norm(np.sin(2 * np.pi * (95 * t + 40 / 18 * (1 - np.exp(-18 * t))))
                    * np.exp(-7 * t))
    return hat_tone()


@lru_cache(maxsize=None)
def band_tone(name, midi):
    f = hz(midi)
    if name == "bass":  # round and plucked, with enough overtones for small speakers
        t = secs(3)
        return norm(sum(n ** -1.6 * np.sin(2 * np.pi * f * n * t)
                        * np.exp(-(0.9 + 0.9 * n) * t) for n in range(1, 8))
                    * np.minimum(1, t / 0.006))
    if name == "organ":  # drawbars with a slow rotary wobble
        t = secs(6)
        bars = ((0.5, 0.5), (1, 1), (1.5, 0.35), (2, 0.6), (3, 0.3), (4, 0.2))
        wobble = 0.0012 * f * np.sin(2 * np.pi * 0.9 * t)
        return norm(sum(a * np.sin(2 * np.pi * f * h * t + h * wobble)
                        for h, a in bars) * (1 + 0.08 * np.sin(2 * np.pi * 0.9 * t)))
    if name == "epiano":  # FM: a mellow body and a bell-like attack
        t = secs(4)
        body = np.sin(2 * np.pi * f * t + 1.1 * np.exp(-2.5 * t) * np.sin(2 * np.pi * f * t))
        bell = np.sin(2 * np.pi * f * t + 0.7 * np.exp(-9 * t) * np.sin(2 * np.pi * 14 * f * t))
        return norm((0.7 * body + 0.3 * bell) * np.exp(-1.1 * t) * np.minimum(1, t / 0.003))
    # guitar: Karplus-Strong plucked string, worked out one period at a time
    n = int(SR * 3.5)
    size = int(SR / f - 0.5)
    pluck = noise(size, midi)
    pluck = np.convolve(np.r_[pluck, pluck], np.ones(5) / 5, "same")[:size]
    period, chunks = pluck - pluck.mean(), []
    for _ in range(n // size + 2):
        chunks.append(period)
        period = 0.4985 * (period + np.roll(period, 1))
    raw = np.concatenate(chunks)
    # Resample slightly so the whole-sample loop is exactly in tune.
    at = np.arange(n) * (size + 0.5) / (SR / f)  # averaging adds half a sample
    out = np.interp(at, np.arange(len(raw)), raw)
    return norm(out * np.minimum(1, secs(3.5) / 0.002))


DRUMS = {"kick", "snare", "tom", "hat"}
BAND = {"bass", "organ", "epiano", "guitar"}
ROOM = {"kick": 0.2, "bass": 0.2}  # share sent to the room; less keeps the low end clear


def mix_notes(notes, seconds, seed, reverb):
    total = int(SR * seconds)
    mix = np.zeros((2, total), dtype=np.float32)
    send = np.zeros((2, total), dtype=np.float32)
    for kind, start, midi, length, volume, pan in notes:
        if kind == "piano":
            tone = piano_tone(midi, min(4, int(volume * 6)))
            n = min(len(tone), int(SR * (length + 0.5)))
            env = np.ones(n, dtype=np.float32)
            release = min(n, int(SR * 0.5))
            env[-release:] = np.linspace(1, 0, release) ** 2
        elif kind in DRUMS:
            tone = drum_tone(kind)
            n = len(tone)
            env = np.ones(n, dtype=np.float32)
        elif kind in BAND:
            tone = band_tone(kind, midi)
            n = min(len(tone), int(SR * (length + 0.12)))
            env = np.ones(n, dtype=np.float32)
            edge = min(n // 2, int(SR * 0.12))
            env[-edge:] = np.linspace(1, 0, edge)
            if kind == "organ":
                env[:edge] = np.linspace(0, 1, edge)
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
        to_room = ROOM.get(kind, 0.5 if kind in DRUMS | BAND else 1.0)
        for ch, side in enumerate((np.cos(angle), np.sin(angle))):
            mix[ch, i:i + n] += sound * side
            send[ch, i:i + n] += sound * side * to_room

    # Room: convolve with softly filtered, decaying noise.
    rng = np.random.default_rng(seed)
    size = int(SR * 2.8)
    decay = np.exp(-np.arange(size) / SR * 2.3)
    fft = 2 ** int(np.ceil(np.log2(total + size)))
    for ch in range(2):
        room = np.convolve(rng.standard_normal(size), np.ones(14) / 14, "same") * decay
        room /= np.sqrt(np.sum(room ** 2))
        wet = np.fft.irfft(np.fft.rfft(send[ch], fft) * np.fft.rfft(room, fft), fft)
        mix[ch] += reverb * wet[:total].astype(np.float32)
    return mix


def render(notes, seconds, seed, reverb=0.28):
    mix = mix_notes(notes, seconds, seed, reverb)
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
            "key": plan_song(a.seed)["key_name"],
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
