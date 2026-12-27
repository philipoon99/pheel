<p align="center"><img src="web/icon-192.png" alt="PHEEL icon" width="96"></p>

# PHEEL

> Hear the way from here to there.

Choose how you feel now and how you'd like to feel, and PHEEL makes one piece of instrumental music that moves from the first feeling to the second.

Every note is composed by rules and every sound is synthesised in Python. There is no AI model, no samples and no outside music service.

**Status:** an early beta for testing the idea.

## Get started

You need Python 3.9 or newer and numpy:

```
pip install numpy
```

[ffmpeg](https://ffmpeg.org) is optional. If it's on your PATH, you also get an MP3 next to each WAV.

### Web page

```
python server.py
```

Open http://localhost:8000, pick your answers and press the button. A three-minute song can take a minute or two to generate, depending on your computer. You can play it, cut out a section and save it.

The server only accepts connections from your own computer. The answers you pick and the songs you make are saved locally in `output/web/`, which git ignores.

### Published version

`python build_site.py` writes a version to `site/` that needs no server: each visitor's browser makes the song itself, using [Pyodide](https://pyodide.org). In this version answers are not sent or saved, unless someone chooses to open the feedback form, a Google Form linked below the song. Pushing to `main` publishes it with GitHub Pages.

### Command line

```
python between_music.py --from "overwhelmed" --to "at peace"
```

This writes three files to `output/`:

| File | What it is |
|---|---|
| `journey.wav` | Moves from the first feeling to the second |
| `matching.wav` | Stays at the second feeling throughout, for comparison |
| `key.json` | The tempo, chord and section of every bar |

Running it again overwrites these files unless you choose another folder with `--out`.

| Option | What it does |
|---|---|
| `--seconds` | Length, 60 to 600 (default 180) |
| `--seed` | Any whole number. Each one gives a different key, melody and set of chords (default 1) |
| `--sound` | `"Calm and soothing"`, `"Balanced and atmospheric"`, `"Energetic and uplifting"` or `"Deep and cinematic"` |
| `--age` | Age group, such as `25-34`. Younger groups get a livelier rhythm |
| `--occupation` | Recorded in `key.json` only. It doesn't change the music |
| `--blind` | Names the two songs blue and green at random, for blind listening |
| `--out` | Output folder |

It knows these feelings, plus common synonyms: overwhelmed, anxious, angry, scattered, unsure, sad, lonely, tired, nostalgic, calm, rested, focused, hopeful, confident, happy and excited. It matches single words, so it doesn't understand phrases like "not calm".

## How it works

1. **Feelings become numbers.** Each feeling has a valence (dark to warm harmony), an energy (speed and busyness) and a warmth (strings).
2. **The song follows a path.** It stays with the first feeling for about the first fifth, shifts gradually, then rests in the second.
3. **The seed plans the song.** It sets the key, melodies, chord progressions and accompaniment patterns.
4. **The band follows the mood.** Drums, bass, organ, electric piano and guitar join the piano and strings, getting busier or calmer with the energy. The tune passes from piano to guitar to electric piano.

## Files

| File | Purpose |
|---|---|
| `between_music.py` | Music generator and command line |
| `server.py` | Local web server for the beta page |
| `build_site.py` | Builds the serverless version for publishing |
| `web/` | The page, icons and background scenes |
| `make_hero_variants.py` | Rebuilds the day and night backgrounds from `web/hero-dusk.svg` |

## Please note

PHEEL is a music project. It isn't medical or mental health care, and it doesn't promise to change how you feel.
