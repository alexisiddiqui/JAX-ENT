"""Figure-level regression: compare the numbers behind each chapter figure with the golden copy.

    python -m jaxent.examples.common.compare_figure_data <spec.yaml> --golden-root DIR --new-root DIR
           [--var name=value ...] [--exact] [--only NAME ...]

Every chapter figure script writes the values it plots to a CSV next to the image. The spec (one per example,
`figure_data.yaml`) lists those tables and the tolerance of each plotted quantity:

    tolerances:            # first matching column glob wins; a float column with no match is an error
      - {columns: ["rec*", "d_rec*"], abs: 0.5}
      - {columns: ["*ho_chi2*"], rel: 0.01}
      - {columns: ["*n_flags*"], exact: true}
    figures:
      - name: recovery_vs_strength
        golden: fitting/.../_selection/figure_data/recovery_vs_strength.csv    # relative to --golden-root
        new: figures/{layout}/recovery_vs_strength.csv                          # relative to --new-root
        keys: [ensemble, sigma, S]          # optional: sort both tables by these before comparing
        listed_rows: {rule: oracle}         # optional: differences in these rows are printed but do not fail
        listed: true                        # optional: the same for the whole table
    exact_abs: 1.0e-12     # optional: rounding allowed by --exact (default 0)

Paths may hold {name} fields filled from --var, and glob patterns that must match the same set of file names on
both sides. Non-float columns (labels, integer counts) must be equal. Float columns must have NaN in the same rows
and agree within the tolerance elsewhere (abs: |new - golden| <= abs; rel: <= rel * |golden|, or <= abs when both
are given, so a column with values near zero can have a floor). --exact ignores the
tolerances and the listed rows and tables, and requires equality everywhere (to exact_abs), for regenerations from
identical inputs. Exit code 0 when every table passes.
"""
import argparse
import fnmatch
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def tolerance_for(column, rules):
    for rule in rules:
        if any(fnmatch.fnmatchcase(column, pat) for pat in rule["columns"]):
            return rule
    return None


def compare_tables(new, gold, rules, exact=False, keys=None, exact_abs=0.0):
    """List of problems (empty when the tables agree)."""
    if list(new.columns) != list(gold.columns):
        return [f"columns differ: new {list(new.columns)} vs golden {list(gold.columns)}"]
    if new.shape != gold.shape:
        return [f"shape differs: new {new.shape} vs golden {gold.shape}"]
    if keys:
        new, gold = (d.sort_values(keys, kind="stable").reset_index(drop=True) for d in (new, gold))
    problems = []
    for c in gold.columns:
        a, b = new[c], gold[c]
        if not (pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b)):
            if not a.astype(str).equals(b.astype(str)):
                problems.append(f"{c}: values differ in {int((a.astype(str) != b.astype(str)).sum())} rows")
            continue
        x, y = a.to_numpy(float), b.to_numpy(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            problems.append(f"{c}: NaN in different rows ({int((np.isnan(x) != np.isnan(y)).sum())})")
            continue
        m = ~np.isnan(y)
        d = np.abs(x[m] - y[m])
        if exact:
            if d.size and d.max() > exact_abs:
                problems.append(f"{c}: not identical, max |d| {d.max():.3g}")
            continue
        rule = tolerance_for(c, rules)
        if rule is None:
            problems.append(f"{c}: no tolerance in the spec for this column")
            continue
        if rule.get("exact"):
            bad = d > 0
        elif "rel" in rule:  # an abs given with rel is a floor, for values near zero
            bad = d > np.maximum(float(rule["rel"]) * np.abs(y[m]), float(rule.get("abs", 0.0)))
        else:
            bad = d > float(rule["abs"])
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())}/{bad.size} values outside tolerance "
                            f"{ {k: v for k, v in rule.items() if k != 'columns'} }, max |d| {d.max():.3g}")
    return problems


def split_listed(table, listed_rows):
    """(required rows, listed rows) of a table; `listed_rows` maps columns to the value that marks a listed row."""
    listed = pd.Series(bool(listed_rows), index=table.index)
    for column, value in (listed_rows or {}).items():
        listed &= table[column] == value
    return tuple(table[m].reset_index(drop=True) for m in (~listed, listed))


def compare_figure(new, gold, fig, spec, exact=False):
    """(problems, notes) for one table of a figure entry; notes are the differences that do not fail."""
    rules, keys = spec.get("tolerances", []), fig.get("keys")
    if exact:
        return compare_tables(new, gold, rules, True, keys, float(spec.get("exact_abs", 0.0))), []
    if fig.get("listed"):
        return [], compare_tables(new, gold, rules, False, keys)
    if not fig.get("listed_rows") or list(new.columns) != list(gold.columns):
        return compare_tables(new, gold, rules, False, keys), []
    (new, new_listed), (gold, gold_listed) = (split_listed(t, fig["listed_rows"]) for t in (new, gold))
    return (compare_tables(new, gold, rules, False, keys),
            compare_tables(new_listed, gold_listed, rules, False, keys))


def expand(root, pattern):
    return sorted(root.glob(pattern)) if any(ch in pattern for ch in "*?[") else [root / pattern]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--golden-root", type=Path, required=True)
    ap.add_argument("--new-root", type=Path, required=True)
    ap.add_argument("--var", action="append", default=[], help="name=value for {name} fields in the spec paths")
    ap.add_argument("--exact", action="store_true", help="require identical values (ignore the tolerances)")
    ap.add_argument("--only", nargs="+", help="compare only these figure names")
    args = ap.parse_args(argv)
    spec = yaml.safe_load(args.spec.read_text())
    fields = dict(v.split("=", 1) for v in args.var)
    n_ok = n_bad = 0
    for fig in spec["figures"]:
        if args.only and fig["name"] not in args.only:
            continue
        golds = expand(args.golden_root, fig["golden"].format(**fields))
        news = expand(args.new_root, fig["new"].format(**fields))
        if not golds or not golds[0].exists():
            print(f"FAIL {fig['name']}: no golden table at {args.golden_root / fig['golden'].format(**fields)}")
            n_bad += 1
            continue
        names = [p.name for p in golds]
        if [p.name for p in news] != names:
            print(f"FAIL {fig['name']}: new tables {[p.name for p in news]} vs golden {names}")
            n_bad += 1
            continue
        for g, n in zip(golds, news):
            problems, notes = compare_figure(pd.read_csv(n), pd.read_csv(g), fig, spec, args.exact)
            label = f"{fig['name']}/{g.name}" if len(golds) > 1 else fig["name"]
            if problems:
                n_bad += 1
                print(f"FAIL {label}:")
                for p in problems:
                    print(f"    {p}")
            else:
                n_ok += 1
                print(f"ok   {label} ({len(pd.read_csv(g))} rows{', exact' if args.exact else ''})")
            for p in notes:
                print(f"    note (does not fail) {p}")
    print(f"FIGURE DATA {'MATCHES' if n_bad == 0 else 'DIFFERS'}: {n_ok} tables ok, {n_bad} failed")
    return 0 if n_bad == 0 and n_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
