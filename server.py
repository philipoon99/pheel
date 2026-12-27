#!/usr/bin/env python3
"""PHEEL beta web page. Run:  python server.py   then open http://localhost:8000

Serves web/index.html, generates journey songs with between_music.py and keeps
each tester's answers (no names) in output/web/responses.jsonl.
"""
import json
import random
import threading
import time
import uuid
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import between_music as bm

ROOT = Path(__file__).parent
WEB = ROOT / "web"
OUT = ROOT / "output" / "web"
SONGS = OUT / "songs"
LOG = OUT / "responses.jsonl"
SECONDS = 180
CHOICES = {
    "gender": ["Woman", "Man", "Non-binary", "Another gender", "Prefer not to say"],
    "age": ["18-24", "25-34", "35-44", "45-54", "55-64", "65+", "Prefer not to say"],
    "occupation": [*bm.OCCUPATIONS, "Other", "Prefer not to say"],
    "sound": list(bm.SOUND),
}
# "From" offers only negative feelings and "to" only positive ones, split by
# valence. Feelings at exactly 0.5 (nostalgic) are in neither list.
NEGATIVE = [k for k, m in bm.MOODS.items() if m.valence < 0.5]
POSITIVE = [k for k, m in bm.MOODS.items() if m.valence > 0.5]
generate_lock = threading.Lock()  # one song at a time; rendering is CPU-heavy


def options():  # also used by build_site.py
    moods = {k: list(asdict(m).values()) for k, m in bm.MOODS.items()}
    return {"moods": moods, "choices": CHOICES, "from": NEGATIVE, "to": POSITIVE}


def generate(form):
    for field, options in CHOICES.items():
        if form.get(field) not in options:
            raise ValueError(f"Please choose your {field}.")
    start, end = form.get("from"), form.get("to")
    if start not in NEGATIVE or end not in POSITIVE:
        raise ValueError("Please choose both feelings.")
    if start == end:
        raise ValueError("Please choose two different feelings.")

    song_id, seed = uuid.uuid4().hex[:12], random.randint(1, 10_000)
    with generate_lock:
        listener = bm.listener_for(form["age"], form["sound"])
        notes, sections = bm.compose(bm.MOODS[start], bm.MOODS[end],
                                     SECONDS, seed, listener)
        bm.save(SONGS / f"{song_id}.wav",
                bm.render(notes, SECONDS, seed, listener.reverb))
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "song": song_id,
              "seed": seed, **{k: form[k] for k in (*CHOICES, "from", "to")}}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"song": f"/songs/{song_id}.wav", "sections": sections}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def translate_path(self, path):
        path = path.split("?", 1)[0]
        if path.startswith("/songs/"):
            name = Path(path).name  # strips any ../
            return str(SONGS / name) if name.endswith(".wav") else str(SONGS / "-")
        return super().translate_path(path)

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/options":
            return self.send_json(options())
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/generate":
            return self.send_json({"error": "Not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 10_000:
                raise ValueError("Bad request.")
            self.send_json(generate(json.loads(self.rfile.read(length))))
        except ValueError as e:  # includes bad JSON
            self.send_json({"error": str(e)}, 400)


if __name__ == "__main__":
    SONGS.mkdir(parents=True, exist_ok=True)
    print("PHEEL beta: http://localhost:8000  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
