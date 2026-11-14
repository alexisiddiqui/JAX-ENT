"""OptaxOptimizer.inner_step_size sets the base optimiser's own step (Adam ignores the gradient pre-scale)."""
import jax.numpy as jnp
import pytest

from jaxent.examples.common.config import OptimizationConfig
from jaxent.src.opt.chunk import run_sequential
from jaxent.src.opt.optimiser import OptaxOptimizer
from jaxent.src.opt.run import _build_chunk_state
from jaxent.tests.modules.optimise.test_module_optimise_convergence import _create_synthetic_simulation


def _loss(model, _target, _index):
    w = model.params.frame_weight_simplex
    loss = jnp.sum((w - jnp.linspace(0.0, 1.0, w.shape[0]) / jnp.sum(jnp.linspace(0.0, 1.0, w.shape[0]))) ** 2)
    return loss, loss


def _first_logit_move(**kwargs):
    simulation, _ = _create_synthetic_simulation()
    optimizer = OptaxOptimizer(optimizer="adam", lr_adjustment=False, clip_value=None, **kwargs)
    state = optimizer.initialise(simulation)
    before = jnp.asarray(state.params.frame_weight_logits)
    carry, inputs, losses, indexes = _build_chunk_state(
        simulation, (jnp.asarray([0.0], dtype=jnp.float32),), -jnp.inf, [-jnp.inf], [0], [_loss], state, optimizer
    )
    result = run_sequential(carry, inputs, 1, 1, optimizer, losses, indexes, 1)
    after = jnp.asarray(result.carry.opt_state.params.frame_weight_logits)
    return float(jnp.max(jnp.abs(after - before)))


def test_default_inner_step_is_one_and_learning_rate_is_normalised_away():
    move_default = _first_logit_move(learning_rate=1.0)
    move_small_lr = _first_logit_move(learning_rate=1e-3)
    assert OptaxOptimizer().inner_step_size == 1.0
    assert move_default == pytest.approx(1.0, rel=1e-3)
    assert move_small_lr == pytest.approx(move_default, rel=1e-3)  # Adam: pre-scale has no effect


def test_inner_step_size_sets_the_adam_step():
    assert _first_logit_move(learning_rate=1.0, inner_step_size=0.1) == pytest.approx(0.1, rel=1e-3)


def test_inner_step_size_survives_pytree_roundtrip_and_validates():
    opt = OptaxOptimizer(inner_step_size=0.25)
    children, aux = opt.tree_flatten()
    assert OptaxOptimizer.tree_unflatten(aux, children).inner_step_size == 0.25
    aux.pop("inner_step_size")
    assert OptaxOptimizer.tree_unflatten(aux, children).inner_step_size == 1.0
    with pytest.raises(ValueError):
        OptaxOptimizer(inner_step_size=0.0)
    assert OptimizationConfig().inner_step_size == 1.0
