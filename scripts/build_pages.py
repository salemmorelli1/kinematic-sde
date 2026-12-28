"""Export the four synthetic replays and only the required site assets."""

import hashlib
import json
import os
import re
from pathlib import Path

from kinematic_sde.api import make_run, results
from kinematic_sde.config import ROOT, Profile

OUT = Path(__file__).resolve().parents[1] / "dist" / "kinematic-sde"


def build() -> None:
    revision = os.environ.get("GITHUB_SHA", "local")
    if revision != "local" and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid revision")
    assets = OUT / "assets"
    data = OUT / "data"
    names = ["app.js", "controller.js", "style.css", "mark.svg"]
    known = {
        OUT / "index.html",
        assets,
        data,
        data / "benchmark.json",
        *(assets / name for name in names),
        *(data / (profile.value + ".json") for profile in Profile),
    }
    if OUT.is_symlink() or any(p.is_symlink() or p not in known for p in OUT.rglob("*")):
        raise ValueError("Unexpected artifact contents")
    assets.mkdir(parents=True, exist_ok=True)
    data.mkdir(exist_ok=True)
    static = ROOT / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    html = html.replace('data-mode="api"', f'data-mode="pages" data-revision="{revision}"')
    for name in names:
        body = (static / name).read_bytes()
        (assets / name).write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()[:12]
        html = html.replace(f'./assets/{name}"', f'./assets/{name}?v={digest}"')
    (data / "benchmark.json").write_text(json.dumps(results(), allow_nan=False), encoding="utf-8")
    for profile in Profile:
        run = make_run(profile)
        (data / (profile.value + ".json")).write_text(run.model_dump_json(), encoding="utf-8")
        print(f"{profile.value}: wrote {len(run.frames)} frames", flush=True)
    (OUT / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
