"""Step 1: inspect TrashNet, remove bad/duplicate images, split 70/15/15."""
import hashlib
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from preprocessing import CLASS_NAMES

SEED = 42
# Two photos are "near duplicates" only if BOTH tests agree (values were chosen
# by looking at sample pairs; one hash alone matched unrelated white-background photos).
MAX_HASH_BITS = 30        # out of 256
MAX_PIXEL_DIFF = 7.0      # mean colour difference, 0-255 scale
# The same object was often photographed several times in a row, so blocks of
# consecutive file numbers are also kept together in one split.
BLOCK_SIZE = 10
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_data"
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"


def download():
    """Clone the official TrashNet repository and unzip the images."""
    repo = RAW / "trashnet"
    if not repo.exists():
        RAW.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/garythung/trashnet", str(repo)], check=True)
    images = RAW / "dataset-resized"
    if not images.exists():
        with zipfile.ZipFile(repo / "data" / "dataset-resized.zip") as z:
            z.extractall(RAW)
    return images


def signature(path):
    """A 256-bit difference hash plus a small colour thumbnail."""
    with Image.open(path) as img:
        grey = np.asarray(img.convert("L").resize((17, 16), Image.LANCZOS), dtype=np.int16)
        thumb = np.asarray(img.convert("RGB").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    return (grey[:, 1:] > grey[:, :-1]).ravel(), thumb.ravel()


def inspect(images):
    rows = []
    for label in CLASS_NAMES:                       # "trash" is excluded here
        for path in sorted((images / label).glob("*.jpg")):
            try:
                with Image.open(path) as img:
                    img.verify()                    # structural check
                with Image.open(path) as img:
                    img.load()                      # full decode check
            except Exception as error:
                print("Corrupted, skipped:", path.name, error)
                continue
            rows.append({"path": path, "label": label,
                         "md5": hashlib.md5(path.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)


def make_groups(df):
    """Join related images into groups (union-find). Returns ids and pair count."""
    signatures = [signature(p) for p in df["path"]]
    hashes = np.array([s[0] for s in signatures])
    thumbs = np.array([s[1] for s in signatures])
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(j)] = find(i)

    pairs = 0
    for i in range(len(df) - 1):
        bits = (hashes[i + 1:] != hashes[i]).sum(axis=1)
        diff = np.abs(thumbs[i + 1:] - thumbs[i]).mean(axis=1)
        for j in np.where((bits <= MAX_HASH_BITS) & (diff <= MAX_PIXEL_DIFF))[0]:
            join(i, int(i + 1 + j))
            pairs += 1

    first_in_block = {}
    for i, row in enumerate(df.itertuples()):
        number = int("".join(c for c in row.path.stem if c.isdigit()))
        key = (row.label, (number - 1) // BLOCK_SIZE)
        join(first_in_block.setdefault(key, i), i)
    return [find(i) for i in range(len(df))], pairs


def split_by_group(df):
    """About 70/15/15 per class. A whole group goes into ONE split (no leakage)."""
    groups = [list(g.index) for _, g in df.groupby("group")]
    random.Random(SEED).shuffle(groups)
    target = {"train": 0.70, "validation": 0.15, "test": 0.15}
    totals = df["label"].value_counts()
    filled = {name: dict.fromkeys(CLASS_NAMES, 0) for name in target}
    split_of = {}
    for members in groups:
        label = df.at[members[0], "label"]
        # put the group where this class is furthest below its target
        name = min(target, key=lambda n: filled[n][label] / (target[n] * totals[label]))
        for i in members:
            split_of[i] = name
            filled[name][df.at[i, "label"]] += 1
    return df.index.map(split_of)


def main():
    RESULTS.mkdir(exist_ok=True)
    df = inspect(download())
    print("\nReadable images per class:\n", df["label"].value_counts().sort_index(), sep="")

    before = len(df)
    df = df.drop_duplicates("md5").reset_index(drop=True)
    print("Exact duplicates removed:", before - len(df))

    df["group"], pairs = make_groups(df)
    print("Near-duplicate pairs kept together:", pairs, "| groups:", df["group"].nunique())

    df["split"] = split_by_group(df)
    assert df.groupby("group")["split"].nunique().max() == 1, "Leakage between splits"

    for split in ["train", "validation", "test"]:
        shutil.rmtree(DATASET / split, ignore_errors=True)
    for row in df.itertuples():
        target = DATASET / row.split / row.label
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(row.path, target / row.path.name)

    table = pd.crosstab(df["label"], df["split"])[["train", "validation", "test"]]
    table["total"] = table.sum(axis=1)
    print("\n", table, sep="")
    table.to_csv(RESULTS / "split_counts.csv")
    df.assign(file=df["path"].map(lambda p: p.name))[["file", "label", "split", "group"]].to_csv(
        RESULTS / "split_manifest.csv", index=False)


if __name__ == "__main__":
    main()
