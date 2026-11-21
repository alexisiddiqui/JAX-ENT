"""OptaxOptimizer(frame_group_ids, frame_group_masses): each group's total frame weight stays fixed."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxent.src.opt.chunk import run_sequential
from jaxent.src.opt.optimiser import OptaxOptimizer, fixed_frame_group_masses, frame_group_log_masses
from jaxent.src.opt.run import _build_chunk_state
from jaxent.tests.modules.optimise.test_module_optimise_convergence import _create_synthetic_simulation

IDS = np.array([0, 0, 1, 1, 1])
MASSES = np.array([0.4, 0.6])
TARGET = jnp.linspace(0.0, 1.0, 5) / 2.5     # (0, .1, .2, .3, .4), sum 1


def _loss(model, _target, _index):
    w = model.params.frame_weight_simplex
    loss = jnp.sum((w - TARGET) ** 2)
    return loss, loss


def _fit(n_steps, ids=IDS, masses=MASSES, start=None):
    simulation, _ = _create_synthetic_simulation()
    if start is not None:
        simulation.params = simulation.params.__class__.from_frame_weights(
            jnp.asarray(start, jnp.float32), model_parameters=simulation.params.model_parameters,
            forward_model_weights=simulation.params.forward_model_weights,
            forward_model_scaling=simulation.params.forward_model_scaling,
            normalise_loss_functions=simulation.params.normalise_loss_functions)
    optimizer = OptaxOptimizer(optimizer="adam", lr_adjustment=False, clip_value=None, inner_step_size=0.02,
                               frame_group_ids=ids, frame_group_masses=masses)
    state = optimizer.initialise(simulation)
    carry, inputs, losses, indexes = _build_chunk_state(
        simulation, (jnp.asarray([0.0], dtype=jnp.float32),), -jnp.inf, [-jnp.inf], [0], [_loss], state, optimizer
    )
    result = run_sequential(carry, inputs, n_steps, 100, optimizer, losses, indexes, 1)
    return jax.nn.softmax(jnp.asarray(result.carry.opt_state.params.frame_weight_logits))


def test_group_masses_stay_fixed_and_fit_reaches_the_constrained_optimum():
    # start: uniform 0.2 each = masses (0.4, 0.6).  Constrained least squares to TARGET:
    # w_i = t_i + (m_g - sum_g t) / n_g  ->  (0.15, 0.25 | 0.1, 0.2, 0.3)   (unconstrained optimum = TARGET)
    w = np.asarray(_fit(3000))
    np.testing.assert_allclose([w[:2].sum(), w[2:].sum()], MASSES, atol=1e-6)
    np.testing.assert_allclose(w, [0.15, 0.25, 0.1, 0.2, 0.3], atol=2e-3)


def test_unconstrained_fit_moves_group_mass():
    simulation, _ = _create_synthetic_simulation()
    optimizer = OptaxOptimizer(optimizer="adam", lr_adjustment=False, clip_value=None, inner_step_size=0.02)
    state = optimizer.initialise(simulation)
    carry, inputs, losses, indexes = _build_chunk_state(
        simulation, (jnp.asarray([0.0], dtype=jnp.float32),), -jnp.inf, [-jnp.inf], [0], [_loss], state, optimizer
    )
    w = np.asarray(jax.nn.softmax(run_sequential(carry, inputs, 3000, 100, optimizer, losses, indexes, 1)
                                  .carry.opt_state.params.frame_weight_logits))
    assert abs(w[:2].sum() - 0.4) > 0.2          # drifts towards TARGET's (0.1, 0.9)


def test_tangent_equals_within_group_reparameterised_gradient():
    rng = np.random.default_rng(0)
    ids = np.array([0, 1, 0, 2, 1, 2, 2])
    m = np.array([0.5, 0.3, 0.2])
    z = jnp.asarray(rng.normal(size=7), jnp.float32)
    # feasible logits: within-group softmax of z scaled to m
    seg = lambda x: jax.ops.segment_sum(jnp.exp(x), jnp.asarray(ids), 3)
    logits = z - jnp.log(seg(z))[ids] + jnp.log(jnp.asarray(m))[ids]
    np.testing.assert_allclose(jnp.exp(frame_group_log_masses(logits, ids, 3)), m, atol=1e-6)
    c = jnp.asarray(rng.normal(size=7), jnp.float32)
    L = lambda l: jnp.sum(c * jax.nn.softmax(l) ** 2)          # any smooth L(w)
    reparam = lambda l: L(l - jnp.log(seg(l))[ids] + jnp.log(jnp.asarray(m))[ids])
    tangent, _ = fixed_frame_group_masses(ids, m)
    g, _ = tangent.update(jax.grad(L)(logits), optax.EmptyState(), logits)
    np.testing.assert_allclose(g, jax.grad(reparam)(logits), atol=1e-6)


def test_validation_infeasible_start_and_roundtrip():
    with pytest.raises(ValueError):
        OptaxOptimizer(frame_group_ids=IDS)                                       # masses missing
    with pytest.raises(ValueError):
        OptaxOptimizer(frame_group_ids=IDS, frame_group_masses=[0.5, 0.6])        # do not sum to one
    with pytest.raises(ValueError):
        OptaxOptimizer(frame_group_ids=[0, 0, 2, 2, 2], frame_group_masses=[0.2, 0.3, 0.5])   # empty group
    with pytest.raises(ValueError, match="fixed group masses"):
        _fit(1, masses=np.array([0.3, 0.7]))                                      # uniform start has (0.4, 0.6)
    w = np.asarray(_fit(1, masses=np.array([0.3, 0.7]), start=[0.1, 0.2, 0.2, 0.25, 0.25]))
    np.testing.assert_allclose([w[:2].sum(), w[2:].sum()], [0.3, 0.7], atol=1e-6)
    opt = OptaxOptimizer(frame_group_ids=IDS, frame_group_masses=MASSES)
    children, aux = opt.tree_flatten()
    back = OptaxOptimizer.tree_unflatten(aux, children)
    assert back.frame_group_masses == (0.4, 0.6) and back._frame_group_ids == (0, 0, 1, 1, 1)
    aux.pop("frame_group_masses"); aux.pop("_frame_group_ids")
    assert OptaxOptimizer.tree_unflatten(aux, children).frame_group_masses is None
    assert OptaxOptimizer().frame_group_masses is None
