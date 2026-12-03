"""Verify local study inputs against the original released Git blobs."""

import argparse
import hashlib
import sys
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
COMMIT = "1806584915020d12d000208147c1c064b026673c"
DIGESTS = {
    "data.py": "4a31f8f23d9d4c6ff21a71a1ab9c3c9d3883e9b3c6f9907abf772b7f16552613",
    "models.py": "6025110d1548b4ec5d015b6c3cef932890e98e2d5b459146c6a74f84d50456ee",
    "artifacts/weights/cnn_11.npz": "37d0d195d39e184e4277196a9ae47abc4df3f896d94761610d717b4a4a1ecf24",
    "artifacts/weights/world_11.npz": "25ee769deb6bc26fb9f1d587149e30262ec8450e752c20c97d4351b83131458b",
    "artifacts/evaluation/summary.json": "15561225f302b42e4af78aac4064336451b1a88d7e484d74e70c83bc4ed0aab3",
    "artifacts/swap_stress.json": "2d1290160080f5a3a7da5f159149e044bc10731a4aa3ad465f83bc51c8829152",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}


def use_source(root):
    for name, expected in DIGESTS.items():
        path = root / name
        contents = path.read_bytes()
        if path.suffix != ".npz":
            contents = contents.replace(b"\r\n", b"\n")  # Git text checkout conventions.
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f"{path} differs from the study input pinned at {COMMIT}")
    sys.path.insert(0, str(root.resolve()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY)
    use_source(parser.parse_args().source)
    print(f"Verified {len(DIGESTS)} source files at {COMMIT}.")
