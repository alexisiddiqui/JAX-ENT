"""Compare the selected strengths of a full run with the golden selection table.

    python -m jaxent.examples.common.compare_picks <new.csv> <golden.csv> --keys rule split ...
           [--where column=glob ...] [--except column=glob ...] [--same column ...]

Rows are matched on --keys. The required rows (every --where matches and no --except does; default all) must select
the same strength S, to 1e-9 relative: the strength grid itself rounds differently in the last digit between
processor types. The --same columns must be equal there too. Differences in the other rows, and drifts above 1e-6 in
the other numeric columns, are listed without failing. Exits 0 (PICKS MATCH) or 1 (PICKS DIFFER).
"""
import argparse
import fnmatch
import sys

import numpy as np
import pandas as pd

STRENGTH_REL = 1e-9
DRIFT_REL = 1e-6


def matches(table, conditions):
    """Boolean mask of the rows matching any `column=glob` condition."""
    mask = pd.Series(False, index=table.index)
    for column, pattern in (c.split("=", 1) for c in conditions):
        mask |= table[column].astype(str).map(lambda v: fnmatch.fnmatchcase(v, pattern))
    return mask


def required_rows(table, where=(), exclude=()):
    mask = ~matches(table, exclude)
    for condition in where:
        mask &= matches(table, [condition])
    return mask


def _close(a, b, rel):
    return np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=rel, atol=0, equal_nan=True)


def compare_picks(new, gold, keys, required=None, same=()):
    """(problems, notes); `required` is a mask over the golden rows (default all)."""
    if list(new.columns) != list(gold.columns):
        return [f"columns differ: new {list(new.columns)} vs golden {list(gold.columns)}"], []
    required = pd.Series(True, index=gold.index) if required is None else required
    order = gold.sort_values(keys, kind="stable").index
    gold, required = gold.loc[order].reset_index(drop=True), required.loc[order].to_numpy()
    new = new.sort_values(keys, kind="stable").reset_index(drop=True)
    if len(new) != len(gold) or not new[keys].astype(str).equals(gold[keys].astype(str)):
        return [f"selected rows differ: new {len(new)}, golden {len(gold)}"], []
    if gold.duplicated(keys).any():
        return [f"keys {keys} do not identify the rows"], []
    if not required.any():
        return ["no required rows"], []
    differs = ~_close(new["S"], gold["S"], STRENGTH_REL)
    for c in same:
        differs |= (new[c].astype(str) != gold[c].astype(str)).to_numpy()

    def rows(mask):
        both = pd.concat([gold[keys], new[["S", *same]].add_suffix("_new"), gold[["S", *same]].add_suffix("_golden")],
                         axis=1)[mask]
        return both.head(20).to_string(index=False)

    problems, notes = [], []
    if (differs & required).any():
        problems.append(f"{int((differs & required).sum())} of {int(required.sum())} required picks differ:\n"
                        + rows(differs & required))
    if (differs & ~required).any():
        notes.append(f"{int((differs & ~required).sum())} of {int((~required).sum())} other picks differ:\n"
                     + rows(differs & ~required))
    for c in gold.columns.difference([*keys, *same, "S"], sort=False):
        if not (pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(gold[c])):
            n = int(((new[c].astype(str) != gold[c].astype(str)).to_numpy() & ~differs).sum())
        else:
            n = int((~_close(new[c], gold[c], DRIFT_REL) & ~differs).sum())
        if n:
            notes.append(f"{c}: differs in {n} rows with the same pick")
    return problems, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("new")
    ap.add_argument("golden")
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--where", nargs="+", default=[], metavar="COLUMN=GLOB")
    ap.add_argument("--except", nargs="+", default=[], metavar="COLUMN=GLOB", dest="exclude")
    ap.add_argument("--same", nargs="+", default=[], metavar="COLUMN")
    args = ap.parse_args(argv)
    new, gold = pd.read_csv(args.new), pd.read_csv(args.golden)
    required = required_rows(gold, args.where, args.exclude)
    problems, notes = compare_picks(new, gold, args.keys, required, args.same)
    for n in notes:
        print(f"  note {n}")
    for p in problems:
        print(f"  DIFF {p}")
    print(f"PICKS {'DIFFER' if problems else 'MATCH'}: {int(required.sum())} required of {len(gold)} rows, {args.new}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
