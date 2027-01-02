"""Compare rebuilt data (splits, features) with the bundled reference copy.

    python -m jaxent.examples.common.compare_outputs <new dir> <reference dir> [--label FEATURES] [--only GLOB ...]

Every file under the reference directory (with --only: every file whose name matches one of the globs) must exist
under the new directory with the same content:
  - JSON (split and feature topologies, folds.json, split_info.json): equal after parsing;
  - CSV (split data): equal cell for cell after parsing, numbers exactly;
  - NPZ (features, precision matrices): the same arrays, exactly;
  - anything else: the same bytes.
Images (*.png) are compared byte for byte but only reported: their bytes depend on the matplotlib version.
Files that exist only in the new directory are ignored.  For every split directory (train_topology.json and
val_topology.json) the train/val fragment counts are printed, so a mismatch shows which fold moved.

Prints "<LABEL> MATCH" and exits 0 when everything is equal, otherwise "<LABEL> DIFFER" and exits 1 (label default
SPLITS).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def same_content(new: Path, ref: Path) -> bool:
    if new.read_bytes() == ref.read_bytes():
        return True
    suffix = ref.suffix.lower()
    if suffix == ".json":
        return json.loads(new.read_text()) == json.loads(ref.read_text())
    if suffix == ".csv":
        a, b = pd.read_csv(new), pd.read_csv(ref)
        return list(a.columns) == list(b.columns) and a.shape == b.shape and a.equals(b)
    if suffix == ".npz":
        with np.load(new, allow_pickle=False) as a, np.load(ref, allow_pickle=False) as b:
            return set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in b.files)
    return False


def fold_counts(split_dir: Path) -> str:
    n = {part: len(json.loads((split_dir / f"{part}_topology.json").read_text())["topologies"])
         for part in ("train", "val")}
    return f"train {n['train']} / val {n['val']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--label", default="SPLITS", help="what is compared, for the verdict line (default SPLITS)")
    ap.add_argument("--only", action="append", default=[], metavar="GLOB",
                    help="compare only reference files whose name matches (repeatable); default every file")
    args = ap.parse_args(argv)
    new_root, ref_root, label = args.new, args.reference, args.label
    if not ref_root.is_dir():
        print(f"{label} DIFFER: no reference directory {ref_root}")
        return 1
    if not new_root.is_dir():
        print(f"{label} DIFFER: no rebuilt directory {new_root}")
        return 1

    def selected(p: Path) -> bool:
        return p.is_file() and (not args.only or any(fnmatch.fnmatch(p.name, g) for g in args.only))

    bad, images_differ, n_files, n_images = [], [], 0, 0
    for ref in sorted(p for p in ref_root.rglob("*") if selected(p)):
        rel = ref.relative_to(ref_root)
        new = new_root / rel
        if ref.suffix.lower() == ".png":
            n_images += 1
            if not new.is_file() or new.read_bytes() != ref.read_bytes():
                images_differ.append(str(rel))
            continue
        n_files += 1
        if not new.is_file():
            bad.append(f"missing {rel}")
        elif not same_content(new, ref):
            bad.append(f"differs {rel}")

    for ref_split in sorted(p.parent for p in ref_root.rglob("train_topology.json")):
        rel = ref_split.relative_to(ref_root)
        new_split = new_root / rel
        new_counts = fold_counts(new_split) if (new_split / "val_topology.json").is_file() else "missing"
        ref_counts = fold_counts(ref_split) if (ref_split / "val_topology.json").is_file() else "missing"
        mark = "" if new_counts == ref_counts else "   <- differs"
        print(f"  {rel}: {new_counts} (reference {ref_counts}){mark}")

    if images_differ:
        print(f"note: {len(images_differ)} of {n_images} images differ in bytes (not checked; matplotlib version): "
              + ", ".join(images_differ[:5]) + (" ..." if len(images_differ) > 5 else ""))
    if not n_files and not n_images:
        print(f"{label} DIFFER: nothing to compare in {ref_root}")
        return 1
    if bad:
        print(f"{label} DIFFER: {len(bad)} of {n_files} files in {new_root} vs {ref_root}")
        for line in bad[:20]:
            print(f"  {line}")
        return 1
    print(f"{label} MATCH: {n_files} files equal to the reference {ref_root}"
          + (f"; images identical: {n_images - len(images_differ)}/{n_images}" if n_images else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
