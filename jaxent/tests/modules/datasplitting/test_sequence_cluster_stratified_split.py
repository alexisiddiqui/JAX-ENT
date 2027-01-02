"""DataSplitter.sequence_cluster_stratified_split: sequence clusters, alternating strata within each, optional groups."""

import numpy as np
import pytest

from jaxent.src.custom_types.HDX import HDX_protection_factor
from jaxent.src.data.loader import ExpD_Dataloader
from jaxent.src.data.splitting.split import DataSplitter
from jaxent.src.interfaces.topology.factory import TopologyFactory

N_RES = 120
SEGMENT_LEN = 3  # residues per "peptide segment"


def residue_pfs(seed=0):
    """Single-residue protection factors 1..N_RES; residues of one segment share a value (one measurement)."""
    rng = np.random.default_rng(seed)
    seg_vals = rng.normal(size=N_RES // SEGMENT_LEN)
    return [
        HDX_protection_factor(
            top=TopologyFactory.from_range("A", r, r, fragment_name=f"res{r}", fragment_index=r - 1),
            protection_factor=float(seg_vals[(r - 1) // SEGMENT_LEN]),
        )
        for r in range(1, N_RES + 1)
    ]


def segment_of(dp):
    return (dp.top.residues[0] - 1) // SEGMENT_LEN


def make_splitter(data, seed=42):
    common = {TopologyFactory.from_range("A", r, r, fragment_name=f"c{r}") for r in range(1, N_RES + 1)}
    return DataSplitter(
        dataset=ExpD_Dataloader(data=data),
        common_residues=common,
        random_seed=seed,
        centrality=False,
        check_trim=False,
        peptide_trim=0,
        min_split_size=4,
    )


def residues(dps):
    return {int(d.top.residues[0]) for d in dps}


@pytest.mark.parametrize("seed", [0, 42, 84])
def test_groups_kept_whole_and_partition(seed):
    data = residue_pfs()
    train, val = make_splitter(data, seed).sequence_cluster_stratified_split(
        n_clusters=3, remove_overlap=True, groups=segment_of
    )
    tr, va = residues(train), residues(val)
    assert tr.isdisjoint(va)
    assert tr | va == set(range(1, N_RES + 1))
    for seg in range(N_RES // SEGMENT_LEN):
        members = set(range(seg * SEGMENT_LEN + 1, (seg + 1) * SEGMENT_LEN + 1))
        assert members <= tr or members <= va, f"segment {seg} split across train/val"


@pytest.mark.parametrize("seed", [0, 42, 84])
def test_every_cluster_in_train_and_val(seed):
    splitter = make_splitter(residue_pfs(), seed)
    train, val = splitter.sequence_cluster_stratified_split(n_clusters=3, groups=segment_of)
    tr, va = residues(train), residues(val)
    assert len(splitter.last_cluster_strata) == 3
    for info in splitter.last_cluster_strata:
        lo, hi = info["span"]
        span = set(range(lo, hi + 1))
        assert span & tr and span & va, f"cluster {info} not represented in both train and val"


def test_deterministic_for_seed():
    a = make_splitter(residue_pfs(), 7).sequence_cluster_stratified_split(groups=segment_of)
    b = make_splitter(residue_pfs(), 7).sequence_cluster_stratified_split(groups=segment_of)
    assert residues(a[0]) == residues(b[0]) and residues(a[1]) == residues(b[1])


def test_default_groups_are_datapoints():
    train, val = make_splitter(residue_pfs()).sequence_cluster_stratified_split(n_clusters=2)
    assert residues(train).isdisjoint(residues(val))
    assert len(train) + len(val) == N_RES


def test_strata_alternate_within_cluster():
    """Within one cluster the sorted groups alternate train/val stratum by stratum."""
    splitter = make_splitter(residue_pfs())
    train, _ = splitter.sequence_cluster_stratified_split(n_clusters=1, groups=segment_of)
    info = splitter.last_cluster_strata[0]
    tr = residues(train)
    seg_vals = residue_pfs()
    segs = sorted(range(N_RES // SEGMENT_LEN),
                  key=lambda s: (seg_vals[s * SEGMENT_LEN].protection_factor, s * SEGMENT_LEN + 1))
    start = 0
    for k, size in enumerate(info["strata_sizes"]):
        want_train = (k % 2 == 0) == info["first_stratum_train"]
        for s in segs[start:start + size]:
            assert ((s * SEGMENT_LEN + 1) in tr) == want_train
        start += size


def overlapping_peptides(seed=0):
    """Peptides of 8 residues starting every 4 residues: neighbours share 4 residues."""
    from jaxent.src.custom_types.HDX import HDX_peptide

    rng = np.random.default_rng(seed)
    return [
        HDX_peptide(
            dfrac=[float(v) for v in rng.uniform(size=3)],
            top=TopologyFactory.from_range("A", s, s + 7, fragment_name=f"pep{i}", fragment_index=i, peptide=True,
                                           peptide_trim=0),
        )
        for i, s in enumerate(range(1, N_RES - 7, 4))
    ]


@pytest.mark.parametrize("seed", [0, 42, 84])
def test_peptide_disjoint_partitions_overlapping_peptides(seed):
    data = overlapping_peptides()
    train, val = make_splitter(data, seed).sequence_cluster_stratified_split(n_clusters=3, peptide_disjoint=True)
    fi = lambda dps: [int(d.top.fragment_index) for d in dps]
    assert set(fi(train)).isdisjoint(fi(val))
    assert sorted(fi(train) + fi(val)) == fi(data)
    assert fi(train) == sorted(fi(train)) and fi(val) == sorted(fi(val))  # dataset order


def test_default_reselection_can_put_overlapping_peptides_in_both_sets():
    """Documents the residue-region re-selection that peptide_disjoint avoids."""
    data = overlapping_peptides()
    train, val = make_splitter(data, 42).sequence_cluster_stratified_split(n_clusters=3)
    assert {int(d.top.fragment_index) for d in train} & {int(d.top.fragment_index) for d in val}


def test_peptide_disjoint_rejects_remove_overlap():
    with pytest.raises(ValueError, match="remove_overlap"):
        make_splitter(overlapping_peptides()).sequence_cluster_stratified_split(peptide_disjoint=True,
                                                                               remove_overlap=True)


@pytest.mark.parametrize("n_clusters", [1, 3])
@pytest.mark.parametrize("seed", [0, 42, 84])
def test_pairs_split_each_value_pair_one_each_way(n_clusters, seed):
    """strata='pairs': within each cluster, value-sorted neighbours (0-1, 2-3, ...) land on opposite sides."""
    data = overlapping_peptides()
    splitter = make_splitter(data, seed)
    train, val = splitter.sequence_cluster_stratified_split(n_clusters=n_clusters, peptide_disjoint=True,
                                                            strata="pairs")
    fi = lambda dps: {int(d.top.fragment_index) for d in dps}
    tr, va = fi(train), fi(val)
    assert tr.isdisjoint(va) and tr | va == set(range(len(data)))
    assert len(splitter.last_cluster_strata) == n_clusters
    starts = np.array([min(d.top.residues) for d in data], float)
    ends = np.array([max(d.top.residues) for d in data], float)
    vals = np.array([np.mean(d.dfrac) for d in data])
    for info in splitter.last_cluster_strata:
        lo, hi = info["span"]
        members = [i for i in range(len(data)) if starts[i] >= lo and ends[i] <= hi]
        assert len(members) == info["n_groups"]
        order = sorted(members, key=lambda i: (vals[i], starts[i]))
        assert [i in tr for i in order] == info["train_by_value"]
        for j in range(0, len(order) - 1, 2):
            assert (order[j] in tr) != (order[j + 1] in tr)


def test_pairs_gives_many_partitions_where_alternating_gives_few():
    data = overlapping_peptides()[:14]
    fi = lambda dps: tuple(sorted(int(d.top.fragment_index) for d in dps))
    parts = {mode: {fi(make_splitter(data, s).sequence_cluster_stratified_split(
        n_clusters=3, peptide_disjoint=True, strata=mode)[0]) for s in range(60)} for mode in ("alternating", "pairs")}
    assert len(parts["pairs"]) > 2 * len(parts["alternating"])


def test_default_strata_unchanged():
    a = make_splitter(residue_pfs(), 7).sequence_cluster_stratified_split(groups=segment_of)
    b = make_splitter(residue_pfs(), 7).sequence_cluster_stratified_split(groups=segment_of, strata="alternating")
    assert residues(a[0]) == residues(b[0])
    with pytest.raises(ValueError, match="strata"):
        make_splitter(residue_pfs()).sequence_cluster_stratified_split(strata="bogus")


@pytest.mark.parametrize("strata", ["alternating", "pairs"])
def test_split_does_not_depend_on_input_order(strata):
    """Evenly tiled spans give k-means tied optima; the split must not depend on the order datapoints arrive in."""
    data = overlapping_peptides()

    def fi(dps):
        return sorted(int(d.top.fragment_index) for d in dps)

    for seed in range(0, 42 * 10, 42):
        ref = fi(make_splitter(data, seed).sequence_cluster_stratified_split(
            n_clusters=3, peptide_disjoint=True, strata=strata)[0])
        for perm in range(5):
            order = np.random.default_rng(perm).permutation(len(data))
            shuffled = [data[i] for i in order]
            train = make_splitter(shuffled, seed).sequence_cluster_stratified_split(
                n_clusters=3, peptide_disjoint=True, strata=strata)[0]
            assert fi(train) == ref, f"seed {seed}, permutation {perm}"
