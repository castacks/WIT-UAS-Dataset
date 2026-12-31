"""Download the WIT-UAS dataset from Hugging Face.

Needs only the Python standard library. No account or access key is required.
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/theairlabcmu/WIT-UAS/resolve/main"
FILES = ["WIT-UAV-Dataset.zip", "WIT-UAV-Dataset_split.zip"]


def download(name, output_dir):
    """Download one file, and give it its final name only when it is complete."""
    target = output_dir / name
    partial = output_dir / (name + ".part")
    with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as response:
        size = int(response.headers["Content-Length"])
        if target.exists() and target.stat().st_size == size:
            print(f"{target} already exists, skipping.")
            return
        print(f"Downloading {name} ({size / 1e9:.2f} GB)...")
        with open(partial, "wb") as f:
            shutil.copyfileobj(response, f, length=1024 * 1024)
    received = partial.stat().st_size
    if received != size:
        raise OSError(f"{name}: received {received} of {size} bytes. Run again.")
    partial.replace(target)
    print(f"Saved {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--files", nargs="+", choices=FILES, default=FILES)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        download(name, args.output_dir)


if __name__ == "__main__":
    main()
