"""Download the two datasets into data/. Safe to run again: existing files are skipped."""
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets"
FILES = {
    "validation.parquet": f"{BASE}/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "davidson.parquet": f"{BASE}/tdavidson/hate_speech_offensive/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
}

# data/ sits next to scripts/, so this works from any folder you run it in.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(name: str, url: str) -> None:
    target = DATA_DIR / name
    if target.exists():
        print(f"skip {name}: already there ({target.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"downloading {name} ...")
    tmp = target.with_suffix(".part")  # a half-finished download never looks like a finished file
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(target)
    print(f"saved {name}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in FILES.items():
        download(name, url)
