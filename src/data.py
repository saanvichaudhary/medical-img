"""Download the chest X-ray dataset and build the frozen 80/20 split.

Only the 800 images in CXR_png are fetched (about 4.4 GB), one file at a time.
The full Kaggle archive holds everything twice and does not fit on a 32 GB
Codespace once it is extracted.

    python src/data.py            -> data/Dataset        (639 train / 161 test)
    python src/data.py --smoke    -> data/Dataset_smoke  (40 train / 16 test)

KAGGLE_USERNAME and KAGGLE_KEY are read from the environment. The dataset is
public, so this also works without them, subject to Kaggle's anonymous limits.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATASET = "nikhilpandey360/chest-xray-masks-and-labels"
DATASET_VERSION = 1
IMAGE_DIRS = ("Lung Segmentation/CXR_png", "data/Lung Segmentation/CXR_png")

CLASSES = {"0": "NORMAL", "1": "TUBERCULOSIS"}  # filename suffix -> class
SEED = 42
TEST_SIZE = 0.2
EXPECTED = {"train": 639, "test": 161}
SMOKE_PER_CLASS = {"train": 20, "test": 8}
SMOKE_EXPECTED = {k: n * len(CLASSES) for k, n in SMOKE_PER_CLASS.items()}


def dataset_dir(smoke: bool) -> Path:
    return DATA_DIR / ("Dataset_smoke" if smoke else "Dataset")


def check_split(counts: dict[str, int], smoke: bool = False) -> None:
    """Raise unless the split has exactly the expected size."""
    expected = SMOKE_EXPECTED if smoke else EXPECTED
    if counts != expected:
        raise AssertionError(
            f"split is {counts}, expected {expected}. "
            "Results are not comparable across different split sizes."
        )


def count_images(root: Path) -> dict[str, int]:
    return {s: len(list(root.glob(f"{s}/*/*.png"))) for s in ("train", "test")}


def _retry(fn, attempts: int = 4):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if getattr(exc, "code", None) in (401, 403, 404) or i == attempts - 1:
                raise
            time.sleep(2 ** (i + 1))


def _list_page(token: str | None) -> dict:
    query = {"datasetVersionNumber": DATASET_VERSION, "pageSize": 200}
    if token:
        query["pageToken"] = token
    request = urllib.request.Request(
        f"https://www.kaggle.com/api/v1/datasets/list/{DATASET}?"
        + urllib.parse.urlencode(query)
    )
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        auth = base64.b64encode(f"{user}:{key}".encode()).decode()
        request.add_header("Authorization", f"Basic {auth}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def list_images() -> list[str]:
    """Dataset paths of every chest X-ray (kagglehub has no listing call)."""
    found: dict[str, list[str]] = {d: [] for d in IMAGE_DIRS}
    token = None
    while True:
        page = _retry(lambda: _list_page(token))
        before = len(found[IMAGE_DIRS[0]])
        for entry in page["datasetFiles"]:
            folder, _, name = entry["name"].rpartition("/")
            if folder in found and name.endswith(".png"):
                found[folder].append(entry["name"])
        token = page.get("nextPageTokenNullable")
        # The listing is sorted, so a page that adds nothing ends the folder.
        # If that ever changes, check_split() fails instead of passing quietly.
        if not token or (before and before == len(found[IMAGE_DIRS[0]])):
            break
    return next((found[d] for d in IMAGE_DIRS if found[d]), [])


def make_split(paths: list[str]) -> dict[str, dict[str, list[str]]]:
    """{split: {class: [paths]}}, split 80/20 separately for each class.

    Paths are sorted first: train_test_split depends on input order, and the old
    notebook passed os.listdir() order, which differs from machine to machine.
    """
    split: dict[str, dict[str, list[str]]] = {"train": {}, "test": {}}
    for suffix, name in CLASSES.items():
        files = sorted(p for p in paths if Path(p).stem.endswith(f"_{suffix}"))
        train, test = train_test_split(files, test_size=TEST_SIZE, random_state=SEED)
        split["train"][name], split["test"][name] = train, test
    check_split({s: sum(map(len, c.values())) for s, c in split.items()})
    return split


def _fetch(path: str, dest: Path) -> None:
    import kagglehub

    handle = f"{DATASET}/versions/{DATASET_VERSION}"
    source = _retry(lambda: kagglehub.dataset_download(handle, path=path))
    try:
        os.link(source, dest)  # no second copy on disk
    except OSError:
        shutil.copyfile(source, dest)


def build(smoke: bool = False) -> Path:
    # Keep the cache next to the split so the files can be hard-linked.
    # kagglehub reads this variable when it is first imported.
    os.environ.setdefault("KAGGLEHUB_CACHE", str(DATA_DIR / ".kagglehub"))

    print("Listing dataset files ...")
    split = make_split(list_images())
    print(f"Split OK: {EXPECTED['train']} train / {EXPECTED['test']} test")

    out = dataset_dir(smoke)
    if out.exists():
        shutil.rmtree(out)

    jobs = []
    for part, classes in split.items():
        for name, paths in classes.items():
            folder = out / part / name
            folder.mkdir(parents=True)
            # train_test_split already shuffled, so a prefix is a random subset.
            chosen = paths[: SMOKE_PER_CLASS[part]] if smoke else paths
            jobs += [(p, folder / Path(p).name) for p in chosen]

    print(f"Fetching {len(jobs)} images (cached files are reused) ...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda job: _fetch(*job), jobs))

    check_split(count_images(out), smoke)
    print(f"Wrote {out}: {count_images(out)}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true",
                        help="fetch only a stratified 40/16 subset of the split")
    build(parser.parse_args().smoke)
