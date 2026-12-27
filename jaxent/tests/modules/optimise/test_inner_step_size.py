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


def _logit_moves(n_steps, **kwargs):
    """Largest frame-logit change of each of the first ``n_steps`` updates."""
    simulation, _ = _create_synthetic_simulation()
    optimizer = OptaxOptimizer(optimizer="adam", lr_adjustment=False, clip_value=None, **kwargs)
    state = optimizer.initialise(simulation)
    logits = [jnp.asarray(state.params.frame_weight_logits)]
    carry, inputs, losses, indexes = _build_chunk_state(
        simulation, (jnp.asarray([0.0], dtype=jnp.float32),), -jnp.inf, [-jnp.inf], [0], [_loss], state, optimizer
    )
    for _ in range(n_steps):
        carry = run_sequential(carry, inputs, 1, 1, optimizer, losses, indexes, 1).carry
        logits.append(jnp.asarray(carry.opt_state.params.frame_weight_logits))
    return [float(jnp.max(jnp.abs(b - a))) for a, b in zip(logits, logits[1:])]


def _first_logit_move(**kwargs):
    return _logit_moves(1, **kwargs)[0]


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


def test_model_step_schedule_constant_by_default_and_cosine_when_set():
    import optax
    from jaxent.src.opt.optimiser import model_step_schedule

    assert model_step_schedule(0.1) == 0.1
    sched = model_step_schedule(0.1, decay_steps=1000, final_fraction=0.0)
    assert float(sched(0)) == pytest.approx(0.1)
    assert float(sched(500)) == pytest.approx(0.05, rel=1e-6)
    assert float(sched(1000)) == pytest.approx(0.0, abs=1e-9)
    assert float(sched(5000)) == pytest.approx(0.0, abs=1e-9)
    assert float(model_step_schedule(0.1, 1000, 0.2)(1000)) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        model_step_schedule(0.1, 0)
    with pytest.raises(ValueError):
        model_step_schedule(0.1, 10, 1.5)


def test_model_step_decay_leaves_frame_step_and_survives_roundtrip():
    # frame-weight step is unchanged by the model-chain decay
    assert _first_logit_move(learning_rate=1.0, inner_step_size=0.1, model_step_decay_steps=10) == pytest.approx(
        0.1, rel=1e-3)
    opt = OptaxOptimizer(inner_step_size=0.1, model_step_decay_steps=500, model_step_decay_final=0.1)
    children, aux = opt.tree_flatten()
    back = OptaxOptimizer.tree_unflatten(aux, children)
    assert (back.model_step_decay_steps, back.model_step_decay_final) == (500, 0.1)
    aux.pop("model_step_decay_steps"); aux.pop("model_step_decay_final")
    back = OptaxOptimizer.tree_unflatten(aux, children)
    assert (back.model_step_decay_steps, back.model_step_decay_final) == (None, 0.0)
    assert OptimizationConfig().model_step_decay_steps is None


def test_frame_step_is_constant_by_default():
    assert OptimizationConfig().frame_step_decay_steps is None
    constant = _logit_moves(4, learning_rate=1.0, inner_step_size=0.1)
    unit_factor = _logit_moves(4, learning_rate=1.0, inner_step_size=0.1, frame_step_decay_steps=4,
                               frame_step_decay_final=1.0)
    assert unit_factor == pytest.approx(constant, rel=1e-6)


def test_frame_step_decay_follows_the_cosine_and_holds_the_final_fraction():
    constant = _logit_moves(1, learning_rate=1.0, inner_step_size=0.1)
    decayed = _logit_moves(1, learning_rate=1.0, inner_step_size=0.1, frame_step_decay_steps=2)
    assert decayed == pytest.approx(constant, rel=1e-6)   # the first update has the full step
    # final fraction 0: nothing moves once the decay is complete
    moves = _logit_moves(4, learning_rate=1.0, inner_step_size=0.1, frame_step_decay_steps=2)
    assert moves[1] > 0 and moves[2:] == [0.0, 0.0]
    # final fraction 0.01 from the second update on: 1 % of the constant-step move (same gradients so far)
    second_constant = _logit_moves(2, learning_rate=1.0, inner_step_size=0.1)[1]
    second = _logit_moves(2, learning_rate=1.0, inner_step_size=0.1, frame_step_decay_steps=1,
                          frame_step_decay_final=0.01)[1]
    assert second == pytest.approx(0.01 * second_constant, rel=1e-3)


def test_frame_step_decay_survives_roundtrip_and_validates():
    opt = OptaxOptimizer(inner_step_size=0.1, frame_step_decay_steps=2000, frame_step_decay_final=0.01)
    children, aux = opt.tree_flatten()
    back = OptaxOptimizer.tree_unflatten(aux, children)
    assert (back.frame_step_decay_steps, back.frame_step_decay_final) == (2000, 0.01)
    assert back.model_step_decay_steps is None   # the two decays are independent
    aux.pop("frame_step_decay_steps"); aux.pop("frame_step_decay_final")
    back = OptaxOptimizer.tree_unflatten(aux, children)
    assert (back.frame_step_decay_steps, back.frame_step_decay_final) == (None, 0.0)
    with pytest.raises(ValueError, match="frame_step_decay_steps"):
        OptaxOptimizer(frame_step_decay_steps=0)
    with pytest.raises(ValueError, match="frame_step_decay_final"):
        OptaxOptimizer(frame_step_decay_steps=10, frame_step_decay_final=1.5)
