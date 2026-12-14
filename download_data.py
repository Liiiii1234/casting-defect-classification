"""Prepare the 300 x 300 casting training split from KaggleHub or a local ZIP."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, Path as ZipPath


DATASET = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"
ROOT = Path(__file__).resolve().parent
DEST = ROOT / "castingimagedata"
EXPECTED = {"ok_front": 2875, "def_front": 3758}


def check_counts(folder):
    for label, count in EXPECTED.items():
        directory = folder / label
        if not directory.is_dir():
            raise ValueError(f"Missing class folder: {label}.")
        found = sum(
            f.is_file() and f.suffix.lower() in {".jpeg", ".jpg", ".png"}
            for f in directory.iterdir()
        )
        if found != count:
            raise ValueError(f"Expected {count} images in {label}, found {found}.")


def install(root):
    # Both pathlib.Path and zipfile.Path support this layout.
    train = root / "casting_data" / "casting_data" / "train"
    if not train.is_dir():
        raise ValueError("Missing casting_data/casting_data/train in the Kaggle download.")

    # Publish the prepared folder only after both classes have been copied.
    with TemporaryDirectory(prefix=".casting-", dir=ROOT) as temp:
        staged = Path(temp) / "castingimagedata"
        for label in EXPECTED:
            target = staged / label
            target.mkdir(parents=True)
            for image in (train / label).iterdir():
                name = image.name
                if not image.is_file() or not name.lower().endswith(".jpeg"):
                    continue
                if "/" in name or "\\" in name or ":" in name:
                    raise ValueError(f"Unexpected image name: {name!r}")
                with image.open("rb") as src, (target / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        check_counts(staged)
        staged.rename(DEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a downloaded Kaggle ZIP offline.")
    args = parser.parse_args()

    if DEST.exists():
        try:
            check_counts(DEST)
        except ValueError as exc:
            raise SystemExit(f"{exc} Existing data left untouched. Check {DEST}.") from exc
        print("Expected image counts already present. Skipping download.")
        return

    if args.archive:
        with ZipFile(args.archive) as archive:
            install(ZipPath(archive))
    else:
        try:
            import kagglehub
        except ImportError as exc:
            raise SystemExit("Install kagglehub with python -m pip install kagglehub "
                             "or pass --archive PATH_TO_ZIP.") from exc
        install(Path(kagglehub.dataset_download(DATASET)))
    print(f"Prepared {sum(EXPECTED.values()):,} training images in {DEST}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, BadZipFile, ValueError) as exc:
        raise SystemExit(f"Dataset setup failed: {exc}") from exc
