#!/usr/bin/env python3
"""Make the day and night hero backgrounds from web/hero-dusk.svg.
Edit the dusk scene, then run: python make_hero_variants.py"""
from pathlib import Path

WEB = Path(__file__).parent / "web"
VARIANTS = {
    "day": [  # blue sky, sun, lamp off, lighter room
        ('stop-color="#18224a"', 'stop-color="#6fa6dc"'), ('stop-color="#34396d"', 'stop-color="#9cc5ea"'),
        ('stop-color="#6f5a85"', 'stop-color="#c8def0"'), ('stop-color="#c98d68"', 'stop-color="#efe4cc"'),
        ('#f6e7c8', '#fff8e0'), ('r="17" fill="#fff8e0"', 'r="26" fill="#fff8e0"'),
        ('<g fill="#e8e6ff" opacity=".6">', '<g fill="#e8e6ff" opacity="0">'),
        ('fill="#151a33"', 'fill="#6f86a0"'),
        ('fill="url(#lamp)"/>', 'fill="url(#lamp)" opacity=".12"/>'),
        ('fill="#e9b673"', 'fill="#c9b79c"'), ('stroke="#ffd9a0" stroke-width="3" opacity=".8"', 'stroke="#ffd9a0" stroke-width="3" opacity="0"'),
        ('fill="#7d8cd6" opacity=".06"', 'fill="#fff1d0" opacity=".14"'),
        ('stop-color="#191925"', 'stop-color="#3a3641"'), ('stop-color="#15121a"', 'stop-color="#2b2730"'),
        ('stop-color="#1d1511"', 'stop-color="#2e231c"'),
        ('stop-color="#000" stop-opacity=".55"', 'stop-color="#000" stop-opacity=".35"'),
    ],
    "night": [  # deep sky, brighter stars, stronger lamp
        ('stop-color="#18224a"', 'stop-color="#060a1c"'), ('stop-color="#34396d"', 'stop-color="#0d1432"'),
        ('stop-color="#6f5a85"', 'stop-color="#191e44"'), ('stop-color="#c98d68"', 'stop-color="#272a52"'),
        ('<g fill="#e8e6ff" opacity=".6">', '<g fill="#e8e6ff" opacity=".95">'),
        ('stop-color="#ffc27a" stop-opacity=".55"', 'stop-color="#ffc27a" stop-opacity=".72"'),
        ('fill="#151a33"', 'fill="#0a0d1e"'),
    ],
}

dusk = (WEB / "hero-dusk.svg").read_text(encoding="utf-8")
for name, swaps in VARIANTS.items():
    svg = dusk
    for old, new in swaps:
        assert old in svg, f"{name}: '{old}' not found in hero-dusk.svg"
        svg = svg.replace(old, new)
    (WEB / f"hero-{name}.svg").write_text(svg, encoding="utf-8")
    print(f"Wrote web/hero-{name}.svg")
