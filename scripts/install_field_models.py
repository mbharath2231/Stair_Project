#!/usr/bin/env python3
"""Extract the fixed field-comparison models from the verified November 23 release."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "269310d5ef73475a9ed5c0b657e4681c9a534ddc4704f6713439d79d5ffde0f3"
PREFIX = "outputs/spatial_validation/clayton_nonlinear_2005_2025/"
FILES = ("run.json", "twenty_full_spatial_model.npz", "twenty_full_spatial_boosting.joblib")


def install(archive, output):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The archive does not match the previously verified model release")
    if output.exists():
        raise ValueError("Choose a fresh model directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".field_models_", dir=output.parent) as temporary:
        work = Path(temporary) / output.name
        work.mkdir()
        records = []
        with ZipFile(archive) as zipped:
            for name in FILES:
                data = zipped.read(PREFIX + name)
                (work / name).write_bytes(data)
                records.append({"archive_path": PREFIX + name, "file": name,
                                "sha256": hashlib.sha256(data).hexdigest()})
        (work / "provenance.json").write_text(json.dumps({"release_asset_id": 784436121,
            "release_asset_sha256": ARCHIVE_SHA256, "files": records}, indent=2) + "\n")
        work.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="clayton-nonlinear-spatial.zip from the November 23 draft release")
    parser.add_argument("--output", type=Path, default=ROOT / "data/ndvi_inputs/field_models_2025")
    args = parser.parse_args()
    install(args.archive, args.output)
    print(args.output.resolve())
