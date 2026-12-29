"""Unit tests of the figure-data comparator (runs in the default test selection; no bundles needed)."""
import numpy as np
import pandas as pd
import yaml

from jaxent.examples.common.compare_figure_data import compare_figure, compare_tables, main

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


def test_abs_with_rel_is_a_floor_near_zero():
    rules = [{"columns": ["chi2*"], "rel": 0.01, "abs": 0.05}, *RULES[:2]]
    gold = table(chi2=(0, 0.0))
    assert compare_tables(table(chi2=(0, 0.04)), gold, RULES) != []  # rel alone: 0 must stay 0
    assert compare_tables(table(chi2=(0, 0.04)), gold, rules) == []
    assert any("chi2" in p for p in compare_tables(table(chi2=(0, 0.06)), gold, rules))
    assert compare_tables(table(chi2=(2, 4.045)), table(), rules) == []  # 4.045 passes on the 0.05 floor, not 1 %
    assert any("chi2" in p for p in compare_tables(table(chi2=(2, 4.06)), table(), rules))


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


def test_listed_rows_and_tables_are_noted_not_failed_unless_exact():
    spec = dict(tolerances=RULES)
    new, in_a, in_b = table(rec=(0, 99.0)), dict(listed_rows={"label": "a"}), dict(listed_rows={"label": "b"})
    assert compare_figure(new, table(), {}, spec)[0] != []
    assert compare_figure(new, table(), in_b, spec)[0] != []                 # the change is in a required row
    for fig in (in_a, dict(listed=True)):
        problems, notes = compare_figure(new, table(), fig, spec)
        assert problems == [] and any("rec" in n for n in notes)
        assert compare_figure(new, table(), fig, spec, exact=True)[0] != []
    assert compare_figure(table().iloc[1:], table(), in_a, spec) == ([], compare_tables(
        table().iloc[:0], table().iloc[:1], RULES))                          # a missing listed row is still reported


def test_exact_abs_allows_rounding_only():
    spec = dict(tolerances=RULES, exact_abs=1e-12)
    assert compare_figure(table(rec=(0, 90 + 1e-13)), table(), {}, spec, exact=True) == ([], [])
    assert compare_figure(table(rec=(0, 90 + 1e-10)), table(), {}, spec, exact=True)[0] != []
    assert compare_figure(table(rec=(0, 90 + 1e-13)), table(), {}, dict(tolerances=RULES), exact=True)[0] != []
