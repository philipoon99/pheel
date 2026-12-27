#!/usr/bin/env python3
"""Build the published version of the beta page, which needs no server.
Run:  python build_site.py   then upload or serve the site/ folder.

The page finds its choices at api/options, as it does with server.py. Here that
is a plain file whose "browser" flag tells the page to make songs itself
(web/generator.js) instead of asking a server."""
import json
import shutil
from pathlib import Path

import server

ROOT = Path(__file__).parent
SITE = ROOT / "site"

shutil.rmtree(SITE, ignore_errors=True)
shutil.copytree(ROOT / "web", SITE)
shutil.copy(ROOT / "between_music.py", SITE)
(SITE / "api").mkdir()
(SITE / "api" / "options").write_text(
    json.dumps({**server.options(), "browser": True, "seconds": server.SECONDS}),
    encoding="utf-8")
print(f"Wrote {SITE}")
