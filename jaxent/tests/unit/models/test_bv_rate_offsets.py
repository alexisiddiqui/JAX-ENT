"""Group ln-rate offsets of the BV uptake forward pass (BV_offset_Model_Parameters)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxent.src.interfaces.simulation import Simulation_Parameters
from jaxent.src.models.HDX.BV.features import BV_input_features
from jaxent.src.models.HDX.BV.parameters import BV_Model_Parameters, BV_offset_Model_Parameters
from jaxent.src.models.HDX.forward import BV_uptake_ForwardPass
from jaxent.src.custom_types.config import Optimisable_Parameters
from jaxent.src.opt.gradients import create_gradient_masks
from jaxent.src.utils.hdf import load_model_parameters_from_hdf5, save_model_parameters_to_hdf5

TIMES = (0.5, 5.0, 50.0)
# group 0: every residue (global shift); group 1: residues 1 and 3 (local shift)
GROUPS = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


@pytest.fixture
def features():
    rng = np.random.default_rng(0)
    return BV_input_features(
        heavy_contacts=jnp.asarray(rng.uniform(0, 4, (4, 6))),
        acceptor_contacts=jnp.asarray(rng.uniform(0, 1.5, (4, 6))),
        k_ints=jnp.asarray([0.2, 1.0, 3.0, 0.05]),
    )


@pytest.fixture
def weights():
    w = np.random.default_rng(1).uniform(0.5, 1.5, 6)
    return jnp.asarray(w / w.sum())


def _base(**kw):
    return BV_Model_Parameters(bv_bc=jnp.array([0.35]), bv_bh=jnp.array([2.0]), timepoints=TIMES, **kw)


def _offset(offsets):
    return BV_offset_Model_Parameters(bv_bc=jnp.array([0.35]), bv_bh=jnp.array([2.0]), timepoints=TIMES,
                                      log_k_offsets=jnp.asarray(offsets, dtype=jnp.float32))


def _scaled(features, factor):
    return BV_input_features(heavy_contacts=features.heavy_contacts, acceptor_contacts=features.acceptor_contacts,
                             k_ints=features.k_ints * jnp.asarray(factor))


@pytest.mark.parametrize("mode", ["rate", "frame_uptake"])
def test_zero_offsets_equal_base_model(features, weights, mode):
    fp = BV_uptake_ForwardPass(mode, rate_offset_groups=GROUPS)
    ref = BV_uptake_ForwardPass(mode).average_frames(features, _base(), weights).uptake
    got = fp.average_frames(features, _offset([0.0, 0.0]), weights).uptake
    np.testing.assert_allclose(got, ref, rtol=1e-6)


@pytest.mark.parametrize("mode", ["rate", "frame_uptake"])
def test_offsets_equal_scaled_k_int(features, weights, mode):
    d, t = -0.7, 2.4
    fp = BV_uptake_ForwardPass(mode, rate_offset_groups=GROUPS)
    got = fp.average_frames(features, _offset([d, t]), weights).uptake
    factor = np.exp(GROUPS @ np.array([d, t]))
    ref = BV_uptake_ForwardPass(mode).average_frames(_scaled(features, factor), _base(), weights).uptake
    np.testing.assert_allclose(got, ref, rtol=1e-5)


def test_per_frame_call_applies_offsets(features):
    fp = BV_uptake_ForwardPass("frame_uptake", rate_offset_groups=GROUPS)
    got = fp(features, _offset([0.3, -1.1])).uptake
    ref = BV_uptake_ForwardPass("frame_uptake")(_scaled(features, np.exp(GROUPS @ np.array([0.3, -1.1]))), _base()).uptake
    np.testing.assert_allclose(got, ref, rtol=1e-5)


def test_gradient_matches_finite_difference(features, weights):
    fp = BV_uptake_ForwardPass("frame_uptake", rate_offset_groups=GROUPS)

    def f(off):
        p = BV_offset_Model_Parameters(bv_bc=jnp.array([0.35]), bv_bh=jnp.array([2.0]), timepoints=TIMES,
                                       log_k_offsets=off)
        return jnp.sum(fp.average_frames(features, p, weights).uptake ** 2)

    x = jnp.array([0.2, -0.4], dtype=jnp.float64) if jax.config.jax_enable_x64 else jnp.array([0.2, -0.4])
    g = jax.jit(jax.grad(f))(x)
    eps = 1e-3
    fd = [(f(x.at[i].add(eps)) - f(x.at[i].add(-eps))) / (2 * eps) for i in range(2)]
    np.testing.assert_allclose(np.asarray(g), np.asarray(fd), rtol=2e-2, atol=1e-4)
    assert np.all(np.abs(np.asarray(g)) > 0)


def test_mismatches_raise(features, weights):
    with pytest.raises(ValueError, match="no rate-offset groups"):
        BV_uptake_ForwardPass("rate").average_frames(features, _offset([0.1]), weights)
    with pytest.raises(ValueError, match="log_k_offsets in the parameters"):
        BV_uptake_ForwardPass("rate", rate_offset_groups=GROUPS).average_frames(features, _offset([0.1]), weights)
    with pytest.raises(ValueError, match="log_k_offsets in the parameters"):
        BV_uptake_ForwardPass("rate", rate_offset_groups=GROUPS).average_frames(features, _base(), weights)
    with pytest.raises(ValueError, match="rows"):
        BV_uptake_ForwardPass("rate", rate_offset_groups=GROUPS[:3]).average_frames(features, _offset([0, 0]), weights)
    with pytest.raises(ValueError):
        BV_uptake_ForwardPass("rate", rate_offset_groups=np.ones(4))


def test_empty_offsets_without_groups_are_the_base_model(features, weights):
    p = BV_offset_Model_Parameters(bv_bc=jnp.array([0.35]), bv_bh=jnp.array([2.0]), timepoints=TIMES)
    got = BV_uptake_ForwardPass("frame_uptake").average_frames(features, p, weights).uptake
    ref = BV_uptake_ForwardPass("frame_uptake").average_frames(features, _base(), weights).uptake
    np.testing.assert_allclose(got, ref, rtol=1e-6)


def test_pytree_arithmetic_and_projection():
    p = _offset([-0.5, 2.0])
    leaves, treedef = jax.tree_util.tree_flatten(p)
    assert len(leaves) == 3
    q = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(q, BV_offset_Model_Parameters)
    np.testing.assert_allclose(q.log_k_offsets, [-0.5, 2.0])
    np.testing.assert_allclose((p - p).log_k_offsets, [0, 0])
    np.testing.assert_allclose((2.0 * p).log_k_offsets, [-1.0, 4.0])
    # bc/bh are clipped at 0, offsets are signed and left alone
    neg = BV_offset_Model_Parameters(bv_bc=jnp.array([-0.1]), bv_bh=jnp.array([2.0]), timepoints=TIMES,
                                     log_k_offsets=jnp.array([-3.0]))
    pr = neg.project()
    assert float(pr.bv_bc[0]) == 0.0 and float(pr.log_k_offsets[0]) == -3.0


def test_hdf5_roundtrip(tmp_path):
    p = _offset([-0.25, 1.5])
    with h5py.File(tmp_path / "p.h5", "w") as f:
        save_model_parameters_to_hdf5(f, "p", p)
    with h5py.File(tmp_path / "p.h5", "r") as f:
        q = load_model_parameters_from_hdf5(f, "p")
    assert isinstance(q, BV_offset_Model_Parameters)
    np.testing.assert_allclose(q.log_k_offsets, [-0.25, 1.5])
    np.testing.assert_allclose(q.bv_bc, [0.35])
    assert tuple(q.timepoints) == TIMES


def test_trainable_mask_selects_offsets_only():
    params = Simulation_Parameters.from_frame_weights(
        jnp.ones(6) / 6, model_parameters=[_offset([0.0, 0.0])],
        forward_model_weights=jnp.ones(1), forward_model_scaling=jnp.ones(1), normalise_loss_functions=jnp.zeros(1),
    )
    mask = create_gradient_masks({Optimisable_Parameters.model_parameters}, params, None,
                                 trainable_model_parameters=frozenset({"log_k_offsets"}))
    m = mask.model_parameters[0]
    assert float(m.bv_bc[0]) == 0.0 and float(m.bv_bh[0]) == 0.0
    np.testing.assert_array_equal(np.asarray(m.log_k_offsets), [1.0, 1.0])


# ---- residue ln PF path (BV_ForwardPass) ----

def test_residue_pf_offsets_shift_log_pf(features):
    from jaxent.src.models.HDX.forward import BV_ForwardPass

    offs = jnp.array([-1.3, 0.4])
    base = BV_ForwardPass()(features, _base()).log_Pf
    shifted = BV_ForwardPass(rate_offset_groups=GROUPS)(features, _offset(offs)).log_Pf
    expected = base - (GROUPS @ np.asarray(offs))[:, None]  # per-frame features (n_res, n_frames)
    np.testing.assert_allclose(np.asarray(shifted), np.asarray(expected), rtol=1e-6)
    mean_feats = BV_input_features(heavy_contacts=features.heavy_contacts.mean(1),
                                   acceptor_contacts=features.acceptor_contacts.mean(1), k_ints=None)
    one_d = BV_ForwardPass(rate_offset_groups=GROUPS)(mean_feats, _offset(offs)).log_Pf
    np.testing.assert_allclose(np.asarray(one_d), np.asarray(expected).mean(1), rtol=1e-6)


def test_residue_pf_offset_matches_uptake_k_int_model(features):
    """ln PF - o on the PF path is the same model as k_int * exp(o) on the rate path (k_obs = k_int / PF)."""
    from jaxent.src.models.HDX.forward import BV_ForwardPass

    offs = jnp.array([0.7, -0.2])
    lnpf = np.asarray(BV_ForwardPass(rate_offset_groups=GROUPS)(features, _offset(offs)).log_Pf)
    k_eff = np.asarray(BV_uptake_ForwardPass(rate_offset_groups=GROUPS)._k_ints(features, _offset(offs)))
    k0 = np.asarray(features.k_ints)
    lnpf0 = np.asarray(BV_ForwardPass()(features, _base()).log_Pf)
    np.testing.assert_allclose(np.log(k_eff[:, None]) - lnpf0, np.log(k0[:, None]) - lnpf, rtol=1e-5)


def test_residue_pf_offset_mismatches_raise(features):
    from jaxent.src.models.HDX.forward import BV_ForwardPass

    with pytest.raises(ValueError, match="no rate-offset groups"):
        BV_ForwardPass()(features, _offset(jnp.array([0.1, 0.2])))
    with pytest.raises(ValueError, match="log_k_offsets"):
        BV_ForwardPass(rate_offset_groups=GROUPS)(features, _offset(jnp.array([0.1])))
    with pytest.raises(ValueError, match="rows"):
        BV_ForwardPass(rate_offset_groups=GROUPS[:3])(features, _offset(jnp.array([0.1, 0.2])))
