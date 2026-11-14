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
