"""Fetch verified input data from a specific OpenLoong revision. No upstream code is run."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
REV = "4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e"
REPO = "loongOpen/OpenLoong-Dyn-Control"


def fetch(item):
    name, expected = item
    dest = ROOT / "official" / name
    if not dest.resolve().is_relative_to((ROOT / "official").resolve()):
        raise ValueError(name)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local input differs, left untouched: {name}")
        return
    for attempt in range(3):
        try:
            response = requests.get(
                f"https://raw.githubusercontent.com/{REPO}/{REV}/{name}", timeout=50
            )
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError(f"Unexpected upstream file: {name}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as target:
                target.write(response.content)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--core", action="store_true", help="omit meshes, enough for training and verification"
    )
    args = parser.parse_args()
    files = json.loads((ROOT / "model_files.json").read_text(encoding="utf8"))
    tasks = [
        (path, digest)
        for path, digest in files.items()
        if not args.core or not path.startswith("models/meshes/")
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, tasks))
    print(f"Checked {len(tasks)} files at {REV}")
