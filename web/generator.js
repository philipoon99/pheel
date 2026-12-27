// Makes the song inside the visitor's browser, for the published site, which has
// no server. Runs between_music.py unchanged through Pyodide (Python in the browser).
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const ready = (async () => {
  const [py, code] = await Promise.all([
    loadPyodide(),
    fetch("between_music.py").then(r => { if (!r.ok) throw new Error("generator missing"); return r.text(); }),
  ]);
  await py.loadPackage("numpy");
  py.FS.writeFile("between_music.py", code);
  return py;
})();
ready.catch(() => {});  // reported when a song is asked for

onmessage = async ({ data }) => {
  try {
    const py = await ready;
    py.globals.set("form_json", JSON.stringify(data));
    py.runPython(`
import json, random
from pathlib import Path
import between_music as bm
form = json.loads(form_json)
seed = random.randint(1, 10_000)
listener = bm.listener_for(form["age"], form["sound"])
notes, _ = bm.compose(bm.MOODS[form["from"]], bm.MOODS[form["to"]], form["seconds"], seed, listener)
bm.save(Path("song.wav"), bm.render(notes, form["seconds"], seed, listener.reverb))
`);
    const wav = py.FS.readFile("song.wav").buffer;
    postMessage({ wav }, [wav]);
  } catch (err) {
    console.error(err);
    postMessage({ error: "Your browser couldn't make the song. Please check your connection and try again, or use a computer if you're on a phone." });
  }
};
