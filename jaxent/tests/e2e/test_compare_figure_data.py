"""Unit tests of the figure-data comparator (runs in the default test selection; no bundles needed)."""
import numpy as np
import pandas as pd
import yaml

from jaxent.examples.common.compare_figure_data import compare_tables, main

RULES = [{"columns": ["S"], "exact": True}, {"columns": ["rec*"], "abs": 0.5}, {"columns": ["chi2*"], "rel": 0.01}]


def table(**changes):
    d = pd.DataFrame(dict(label=["a", "b", "c"], n_flags=[0, 1, 2], S=[0.1, 1.0, 10.0], rec=[90.0, 95.0, np.nan],
                          chi2=[1.0, 2.0, 4.0]))
    for col, (row, value) in changes.items():
        d.loc[row, col] = value
    return d


def test_identical_tables_pass_exact_and_tolerant():
    assert compare_tables(table(), table(), RULES) == []
    assert compare_tables(table(), table(), RULES, exact=True) == []


def test_within_tolerance_passes_but_not_exact():
    new = table(rec=(0, 90.4), chi2=(1, 2.019))
    assert compare_tables(new, table(), RULES) == []
    assert compare_tables(new, table(), RULES, exact=True) != []


def test_outside_tolerance_fails():
    assert any("rec" in p for p in compare_tables(table(rec=(0, 90.6)), table(), RULES))
    assert any("chi2" in p for p in compare_tables(table(chi2=(2, 4.05)), table(), RULES))
    assert any("S" in p for p in compare_tables(table(S=(1, 1.0000001)), table(), RULES))


def test_labels_counts_and_nan_pattern_must_match():
    assert any("label" in p for p in compare_tables(table(label=(0, "z")), table(), RULES))
    assert any("n_flags" in p for p in compare_tables(table(n_flags=(1, 2)), table(), RULES))
    assert any("NaN" in p for p in compare_tables(table(rec=(2, 50.0)), table(), RULES))


def test_float_column_without_tolerance_is_an_error():
    new, gold = table().assign(extra=1.5), table().assign(extra=1.5)
    assert any("no tolerance" in p for p in compare_tables(new, gold, RULES))


def test_shape_and_columns_must_match():
    assert compare_tables(table().iloc[:2], table(), RULES) != []
    assert compare_tables(table().drop(columns="chi2"), table(), RULES) != []


def test_cli_with_globs_and_vars(tmp_path):
    gold, new = tmp_path / "gold" / "x_residue", tmp_path / "new" / "figs" / "x_residue"
    for d in (gold, new):
        d.mkdir(parents=True)
        table().to_csv(d / "t1.csv", index=False)
        table().to_csv(d / "t2.csv", index=False)
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump(dict(tolerances=RULES, figures=[
        dict(name="x", golden="x_{layout}/*.csv", new="figs/x_{layout}/*.csv")])))
    args = [str(spec), "--golden-root", str(tmp_path / "gold"), "--new-root", str(tmp_path / "new"), "--var",
            "layout=residue"]
    assert main(args) == 0
    table(rec=(0, 99.0)).to_csv(new / "t2.csv", index=False)
    assert main(args) == 1
    (new / "t2.csv").unlink()
    assert main(args) == 1                                    # a golden table with no new counterpart fails
