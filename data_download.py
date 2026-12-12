"""
Automated data download script for NeuroSono-Net datasets.

Usage:
    python data/data_download.py --all --output_dir data/raw/
    python data/data_download.py --zenodo --output_dir data/raw/
    python data/data_download.py --kaggle --output_dir data/raw/
    python data/data_download.py --github --output_dir data/raw/

Requirements:
    pip install zenodo-get kaggle
    Kaggle credentials at ~/.kaggle/kaggle.json
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ZENODO_DOIS = {
    "hc18":           ("10.5281/zenodo.1322001", "hc18"),
    "fetal_biometry": ("10.5281/zenodo.8265464", "biometry"),
    "fetal_planes":   ("10.5281/zenodo.3904280", "fetal_planes"),
}

KAGGLE_DATASETS = {
    "fetal_head_seg": ("ankit8467/fetal-head-ultrasound-dataset-for-image-segment",
                       "fetal_head_seg"),
    "ultrasound_fetus": ("orvile/ultrasound-fetus-dataset", "ultrasound_fetus"),
}

GITHUB_REPOS = {
    "brainus": ("https://github.com/DanYuan001/BrainImgSegment.git", "brainus"),
}


def download_zenodo(doi: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["zenodo_get", doi, "-o", str(dest)],
            check=True
        )
        print(f"  ✓ Zenodo {doi} → {dest}")
        return True
    except FileNotFoundError:
        print("  ✗ zenodo_get not found. Install: pip install zenodo-get")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ zenodo_get failed: {e}")
    return False


def download_kaggle(dataset_slug: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_slug,
             "-p", str(dest), "--unzip"],
            check=True
        )
        print(f"  ✓ Kaggle {dataset_slug} → {dest}")
        return True
    except FileNotFoundError:
        print("  ✗ kaggle CLI not found. Install: pip install kaggle")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ kaggle download failed: {e}")
    return False


def clone_github(url: str, dest: Path) -> bool:
    if dest.exists():
        print(f"  ✓ {dest} already exists — skipping clone")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", url, str(dest)], check=True)
        print(f"  ✓ Cloned {url} → {dest}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ✗ git clone failed: {e}")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/raw/")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--zenodo", action="store_true")
    parser.add_argument("--kaggle", action="store_true")
    parser.add_argument("--github", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.all or args.zenodo:
        print("\n[Zenodo datasets]")
        for key, (doi, subdir) in ZENODO_DOIS.items():
            download_zenodo(doi, out / subdir)

    if args.all or args.kaggle:
        print("\n[Kaggle datasets]")
        for key, (slug, subdir) in KAGGLE_DATASETS.items():
            download_kaggle(slug, out / subdir)

    if args.all or args.github:
        print("\n[GitHub repositories]")
        for key, (url, subdir) in GITHUB_REPOS.items():
            clone_github(url, out / subdir)

    print(f"\nDownloads complete. Raw data in: {out.resolve()}")
    print("Next: python data/data_preprocessing.py --raw_dir data/raw/ --output_dir data/partitions/")


if __name__ == "__main__":
    main()
