import logging
import warnings
from collections.abc import Sequence
from typing import Any, Callable, Optional

import chex
import jax
import jax.numpy as jnp
import optax
from jax import Array
from jax.tree_util import register_pytree_node_class

from jaxent.src.custom_types import InitialisedSimulation
from jaxent.src.custom_types.config import Optimisable_Parameters
from jaxent.src.custom_types.features import Output_Features
from jaxent.src.data.loader import ExpD_Dataloader
from jaxent.src.interfaces.model import Model_Parameters
from jaxent.src.interfaces.simulation import Simulation_Parameters
from jaxent.src.opt.base import (
    JaxEnt_Loss,
    LossComponents,
    OptimizationHistory,
    OptimizationState,
)
from jaxent.src.opt.gradients import create_gradient_masks, mask_gradients

LOGGER = logging.getLogger("jaxent.opt")


def _clone_optimization_state(state: OptimizationState) -> OptimizationState:
    """Clone state leaves so donated buffers are not reused by later calls."""
    def _clone_leaf(x):
        if isinstance(x, jax.Array):
            return jnp.array(x, copy=True)
        return x

    return jax.tree_util.tree_map(_clone_leaf, state)


def project_model_parameters() -> optax.GradientTransformation:
    """Rewrite updates so each ``Model_Parameters`` lands on its ``project()`` domain.

    Only slots a parameter class lists in ``nonnegative_params`` are constrained;
    raw (softplus) parameterisations and signed slots are left untouched.
    """

    def _is_model_parameters(x) -> bool:
        return isinstance(x, Model_Parameters)

    def _project_update(update, param):
        if not _is_model_parameters(param):
            return update
        projected = jax.tree_util.tree_map(jnp.add, param, update).project()
        return jax.tree_util.tree_map(jnp.subtract, projected, param)

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("project_model_parameters requires params")
        updates = jax.tree_util.tree_map(
            _project_update, updates, params, is_leaf=_is_model_parameters
        )
        return updates, state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update_fn)


def _check_frame_groups(group_ids, masses):
    """Validated (int32 group ids (n_frames,), float64 masses (n_groups,)) for fixed frame-group masses."""
    import numpy as np

    ids = np.asarray(group_ids)
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("frame_group_ids must be a 1-D integer array (one group per frame)")
    if ids.min() < 0 or ids.max() >= m.size:
        raise ValueError(f"frame_group_ids must lie in [0, {m.size})")
    if np.any(np.bincount(ids, minlength=m.size) == 0):
        raise ValueError("every frame group must contain at least one frame")
    if not np.all(m > 0) or abs(m.sum() - 1.0) > 1e-6:
        raise ValueError("frame_group_masses must be positive and sum to one")
    return ids.astype(np.int32), m


def _segment_logsumexp(x, ids, n):
    top = jax.ops.segment_max(x, ids, num_segments=n)
    return top + jnp.log(jax.ops.segment_sum(jnp.exp(x - top[ids]), ids, num_segments=n))


def frame_group_log_masses(logits, group_ids, n_groups: int):
    """log of the softmax(logits) mass in each frame group."""
    ids = jnp.asarray(group_ids)
    return _segment_logsumexp(logits, ids, n_groups) - jax.nn.logsumexp(logits)


def fixed_frame_group_masses(group_ids, masses) -> tuple[optax.GradientTransformation, optax.GradientTransformation]:
    """Hold the total frame weight of each group fixed: w_i = m_g(i) * softmax of the logits within group g(i).

    Returns ``(tangent, retract)`` for the frame-weight chain, used as ``[tangent, base optimiser, retract]``:

    * ``tangent`` maps the logit gradient G (taken at feasible logits, where softmax(logits) = w) to the
      gradient of the within-group parameterisation, G_i - s_i * sum_{j in g(i)} G_j with s = w / m_g(i);
      for a loss L(w) this is w_i (dL/dw_i - mean_{w, g(i)} dL/dw), so no update moves mass between groups.
    * ``retract`` maps the updated logits l back onto the constraint set, l_i - logsumexp_{g(i)}(l) + log m_g(i)
      (the minimum-KL projection onto fixed group masses), removing round-off and base-optimiser drift.

    Every loss that reads ``softmax(frame_weight_logits)`` then sees weights with the fixed group masses.  For
    nested 0/1 constraint indicators (e.g. cumulative opening levels) the groups are the shells between levels,
    and fixing their masses is the same as holding the constraint expectations at their targets.
    """
    ids_np, m_np = _check_frame_groups(group_ids, masses)
    n = int(m_np.size)
    ids = jnp.asarray(ids_np)
    log_m = jnp.log(jnp.asarray(m_np))

    def _apply(fn, updates, params):
        if params is None:
            raise ValueError("fixed_frame_group_masses requires params")
        return jax.tree_util.tree_map(fn, updates, params)

    def tangent_update(updates, state, params=None):
        def leaf(g, p):
            s = jnp.exp(p - _segment_logsumexp(p, ids, n)[ids])
            return g - s * jax.ops.segment_sum(g, ids, num_segments=n)[ids]
        return _apply(leaf, updates, params), state

    def retract_update(updates, state, params=None):
        def leaf(u, p):
            new = p + u
            proj = new - _segment_logsumexp(new, ids, n)[ids] + log_m[ids].astype(new.dtype)
            return proj - p
        return _apply(leaf, updates, params), state

    init = lambda params: optax.EmptyState()
    return optax.GradientTransformation(init, tangent_update), optax.GradientTransformation(init, retract_update)


def model_step_schedule(inner_step_size: float, decay_steps: int | None = None, final_fraction: float = 0.0,
                        name: str = "model_step_decay"):
    """Base-optimiser step for the model-parameter chain: constant ``inner_step_size``, or a cosine decay from
    it to ``final_fraction * inner_step_size`` over ``decay_steps`` optimiser updates (then held).  Called with
    ``inner_step_size=1`` it gives the frame-weight decay factor.

    A decaying step lets non-smooth penalties (e.g. the L1 ``model_params_L1_loss``) settle: with a constant Adam
    step the parameter keeps oscillating around the kink of |theta - theta_0|.  ``name`` is the option prefix used in
    error messages.
    """
    if decay_steps is None:
        return float(inner_step_size)
    if not int(decay_steps) > 0:
        raise ValueError(f"{name}_steps must be a positive integer")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError(f"{name}_final must be in [0, 1]")
    return optax.cosine_decay_schedule(init_value=float(inner_step_size), decay_steps=int(decay_steps),
                                       alpha=float(final_fraction))


@register_pytree_node_class
class OptaxOptimizer:
    learning_rate: float
    optimizer: optax.GradientTransformation
    parameter_partition_masks: set[Optimisable_Parameters]
    clip_value: Optional[float]
    history: OptimizationHistory
    plateau_denominator: float
    step: Callable
    model_parameters_lr_scale: float
    lr_adjustment: bool
    inner_step_size: float
    update_all_models: bool = False
    _gradient_mask: Simulation_Parameters
    _current_lr: float
    _current_model_lr: float

    def __init__(
        self,
        learning_rate: float = 1e-4,
        optimizer: str = "adam",
        parameter_partition_masks: set[Optimisable_Parameters] = {
            Optimisable_Parameters.frame_weights,
        },
        clip_value: Optional[float] = 1.0,
        force_simplex: Optional[bool] = None,
        plateau_denominator: float = 1.005,
        model_parameters_lr_scale: float = 1.0,
        trainable_model_parameters: frozenset[str] | None = None,
        lr_adjustment: bool = True,
        inner_step_size: float = 1.0,
        model_step_decay_steps: int | None = None,
        model_step_decay_final: float = 0.0,
        frame_step_decay_steps: int | None = None,
        frame_step_decay_final: float = 0.0,
        frame_group_ids: Any = None,      # (n_frames,) ints, e.g. a numpy array
        frame_group_masses: Any = None,   # (n_groups,) floats
    ):
        """
        Note on step sizes: ``learning_rate`` (and ``model_parameters_lr_scale``) multiply the gradients
        before they reach the base optimiser.  Scale-invariant optimisers such as Adam normalise that
        factor away, so under Adam the per-step parameter move is set by ``inner_step_size`` (the base
        optimiser's own learning rate), i.e. up to ~``inner_step_size`` per frame logit per step.  The
        default 1.0 reproduces the historical behaviour exactly.

        ``model_step_decay_steps`` (default None = constant) cosine-decays the model-parameter chain's base step
        from ``inner_step_size`` to ``model_step_decay_final * inner_step_size`` over that many updates
        (:func:`model_step_schedule`).  It does not affect the frame weights.

        ``frame_step_decay_steps`` / ``frame_step_decay_final`` do the same for the frame-weight chain, independently.
        With a constant Adam step the weights keep moving around the optimum, so CPU rounding decides where a fit
        stops; the decay lets them settle.

        ``frame_group_ids`` (one group index per frame) with ``frame_group_masses`` (one positive mass per group,
        summing to one) hold each group's total frame weight fixed throughout the fit
        (:func:`fixed_frame_group_masses`): only the weights within a group are optimised.  The initial frame
        weights must already carry those masses (checked in :meth:`initialise`).  Default None = unconstrained.
        """
        if not inner_step_size > 0:
            raise ValueError("inner_step_size must be positive")
        self.inner_step_size = float(inner_step_size)
        model_step = model_step_schedule(inner_step_size, model_step_decay_steps, model_step_decay_final)
        self.model_step_decay_steps = None if model_step_decay_steps is None else int(model_step_decay_steps)
        self.model_step_decay_final = float(model_step_decay_final)
        frame_step_factor = model_step_schedule(1.0, frame_step_decay_steps, frame_step_decay_final, "frame_step_decay")
        self.frame_step_decay_steps = None if frame_step_decay_steps is None else int(frame_step_decay_steps)
        self.frame_step_decay_final = float(frame_step_decay_final)
        self.parameter_partition_masks = parameter_partition_masks
        self.clip_value = clip_value
        self.history = OptimizationHistory()
        self.model_parameters_lr_scale = model_parameters_lr_scale
        self.trainable_model_parameters = trainable_model_parameters
        if not isinstance(lr_adjustment, bool):
            raise ValueError("lr_adjustment must be a boolean")
        self.lr_adjustment = lr_adjustment
        self.plateau_denominator = plateau_denominator
        self.learning_rate = learning_rate
        self.update_all_models = False

        self._current_lr = float(learning_rate)
        self._current_model_lr = float(learning_rate * model_parameters_lr_scale)

        if optimizer.lower() == "adam":
            base_optimizer_fn = optax.adam
        elif optimizer.lower() == "sgd":
            base_optimizer_fn = optax.sgd
        elif optimizer.lower() == "adagrad":
            base_optimizer_fn = optax.adagrad
        elif optimizer.lower() == "adamw":
            base_optimizer_fn = optax.adamw
        elif optimizer.lower() == "rmsprop":
            base_optimizer_fn = optax.rmsprop
        elif optimizer.lower() == "lbfgs":
            base_optimizer_fn = optax.lbfgs
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}")

        # Base-optimiser chains use inner_step_size (default 1.0). Dynamic per-step scaling is applied to gradients.
        frame_chain = []
        if clip_value is not None:
            frame_chain.append(optax.clip(clip_value))
        self.frame_group_masses = None
        self._frame_group_ids = None
        if (frame_group_ids is None) != (frame_group_masses is None):
            raise ValueError("frame_group_ids and frame_group_masses must be given together")
        if frame_group_ids is not None:
            ids_np, m_np = _check_frame_groups(frame_group_ids, frame_group_masses)
            self.frame_group_masses = tuple(float(x) for x in m_np)
            self._frame_group_ids = tuple(int(x) for x in ids_np)   # hashable: stored in pytree aux_data
            tangent, retract = fixed_frame_group_masses(ids_np, m_np)
            frame_chain.append(tangent)
        frame_chain.append(optax.inject_hyperparams(base_optimizer_fn)(learning_rate=self.inner_step_size))
        if frame_step_decay_steps is not None:
            frame_chain.append(optax.scale_by_schedule(frame_step_factor))
        if frame_group_ids is not None:
            frame_chain.append(retract)

        model_chain = []
        if clip_value is not None:
            model_chain.append(optax.clip(clip_value))
        model_chain.append(optax.inject_hyperparams(base_optimizer_fn)(learning_rate=model_step))
        model_chain.append(project_model_parameters())

        other_chain = []
        if clip_value is not None:
            other_chain.append(optax.clip(clip_value))
        other_chain.append(optax.inject_hyperparams(base_optimizer_fn)(learning_rate=self.inner_step_size))

        self.optimizer = optax.multi_transform(
            transforms={
                "frame": optax.chain(*frame_chain),
                "model": optax.chain(*model_chain),
                "other": optax.chain(*other_chain),
            },
            param_labels=Simulation_Parameters.param_labels,
        )

        if force_simplex is not None:
            warnings.warn(
                "force_simplex is deprecated and ignored; frame-weight simplex values "
                "are now always derived from logits.",
                DeprecationWarning,
                stacklevel=2,
            )

        self._gradient_mask = None  # type: ignore[assignment]
        self.step = self._step

    @property
    def current_learning_rate(self) -> float:
        return self._current_lr

    @property
    def current_model_learning_rate(self) -> float:
        return self._current_model_lr

    def tree_flatten(self):
        children = (
            self.history,
            self._gradient_mask,
        )
        aux_data = {
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "parameter_partition_masks": self.parameter_partition_masks,
            "clip_value": self.clip_value,
            "plateau_denominator": self.plateau_denominator,
            "step": self.step,
            "model_parameters_lr_scale": self.model_parameters_lr_scale,
            "trainable_model_parameters": self.trainable_model_parameters,
            "lr_adjustment": self.lr_adjustment,
            "inner_step_size": self.inner_step_size,
            "model_step_decay_steps": self.model_step_decay_steps,
            "model_step_decay_final": self.model_step_decay_final,
            "frame_step_decay_steps": self.frame_step_decay_steps,
            "frame_step_decay_final": self.frame_step_decay_final,
            "frame_group_masses": self.frame_group_masses,
            "_frame_group_ids": self._frame_group_ids,
            "update_all_models": self.update_all_models,
            "_current_lr": self._current_lr,
            "_current_model_lr": self._current_model_lr,
        }
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        self = cls.__new__(cls)
        self.history = children[0]
        self._gradient_mask = children[1]

        self.learning_rate = aux_data["learning_rate"]
        self.optimizer = aux_data["optimizer"]
        self.parameter_partition_masks = aux_data["parameter_partition_masks"]
        self.clip_value = aux_data["clip_value"]
        self.plateau_denominator = aux_data["plateau_denominator"]
        self.step = aux_data.get("step", self._step)
        self.model_parameters_lr_scale = aux_data.get("model_parameters_lr_scale", 1.0)
        self.trainable_model_parameters = aux_data.get("trainable_model_parameters")
        self.lr_adjustment = aux_data.get("lr_adjustment", True)
        self.inner_step_size = aux_data.get("inner_step_size", 1.0)
        self.model_step_decay_steps = aux_data.get("model_step_decay_steps")
        self.model_step_decay_final = aux_data.get("model_step_decay_final", 0.0)
        self.frame_step_decay_steps = aux_data.get("frame_step_decay_steps")
        self.frame_step_decay_final = aux_data.get("frame_step_decay_final", 0.0)
        self.frame_group_masses = aux_data.get("frame_group_masses")
        self._frame_group_ids = aux_data.get("_frame_group_ids")
        self.update_all_models = aux_data.get("update_all_models", False)
        self._current_lr = aux_data.get("_current_lr", self.learning_rate)
        self._current_model_lr = aux_data.get(
            "_current_model_lr",
            self.learning_rate * self.model_parameters_lr_scale,
        )
        return self

    def initialise(
        self,
        model: InitialisedSimulation,
        optimisable_funcs: Optional[list[bool] | Array] = None,
        _jit_test_args: Optional[
            tuple[
                Sequence[
                    ExpD_Dataloader[Any]
                    | Model_Parameters
                    | Output_Features
                    | Array
                    | Simulation_Parameters
                ],
                Sequence[JaxEnt_Loss],
                Sequence[int],
            ]
        ] = None,
    ) -> OptimizationState:
        """Initialize optimization state and pre-compute gradient masks."""
        params = model.params
        if self.frame_group_masses is not None:
            got = jnp.exp(frame_group_log_masses(params.frame_weight_logits, jnp.asarray(self._frame_group_ids),
                                                 len(self.frame_group_masses)))
            want = jnp.asarray(self.frame_group_masses)
            if not bool(jnp.all(jnp.abs(got - want) <= 1e-5 + 1e-4 * want)):
                raise ValueError(f"initial frame weights do not carry the fixed group masses: {got} vs {want}")
        if isinstance(optimisable_funcs, list):
            optimisable_funcs = jnp.array(optimisable_funcs, dtype=jnp.float32)
            optimisable_funcs = jnp.round(optimisable_funcs)

        self._gradient_mask = create_gradient_masks(
            self.parameter_partition_masks,
            params,
            optimisable_funcs,
            self.trainable_model_parameters,
        )

        opt_state = self.optimizer.init(params)  # type: ignore[arg-type]
        self.history = OptimizationHistory()
        self._current_lr = float(self.learning_rate)
        self._current_model_lr = float(self.learning_rate * self.model_parameters_lr_scale)

        self.step = self._step
        if _jit_test_args is not None:
            data_targets, loss_functions, indexes = _jit_test_args
            smoke_state = OptimizationState(params=params, opt_state=opt_state)
            try:
                _ = self.step(
                    self,
                    smoke_state,
                    model,
                    tuple(data_targets),
                    tuple(loss_functions),
                    tuple(indexes),
                )
                self.step = jax.jit(
                    self._step,
                    static_argnames=("loss_functions", "indexes"),
                )
                # Smoke call with cloned state because donated buffers are invalidated.
                _ = self.step(
                    self,
                    _clone_optimization_state(smoke_state),
                    model,
                    tuple(data_targets),
                    tuple(loss_functions),
                    tuple(indexes),
                )
                LOGGER.info("Optimizer step JIT compilation successful.")
            except Exception as exc:  # pragma: no cover - defensive fallback
                LOGGER.warning("Optimizer step JIT compilation failed; using eager step: %s", exc)
                self.step = self._step

        return OptimizationState(params=params, opt_state=opt_state)

    @staticmethod
    def _scale_gradients(
        grads: Simulation_Parameters,
        lr: Array,
        model_lr: Array,
    ) -> Simulation_Parameters:
        scaled_model_parameters = [
            jax.tree_util.tree_map(lambda g: g * model_lr, model_param)
            for model_param in grads.model_parameters
        ]
        return Simulation_Parameters(
            frame_weight_logits=jax.tree_util.tree_map(
                lambda g: g * lr, grads.frame_weight_logits
            ),
            model_parameters=scaled_model_parameters,
            normalise_loss_functions=grads.normalise_loss_functions * lr,
            forward_model_weights=grads.forward_model_weights * lr,
            forward_model_scaling=grads.forward_model_scaling * lr,
        )

    @staticmethod
    def _step_with_rates(
        optimizer: "OptaxOptimizer",
        state: OptimizationState,
        simulation: InitialisedSimulation,
        data_targets: tuple[
            ExpD_Dataloader | Model_Parameters | Output_Features | Array | Simulation_Parameters,
            ...,
        ],
        loss_functions: tuple[JaxEnt_Loss, ...],
        indexes: tuple[int, ...],
        lr: Array,
        model_lr: Array,
        base_lr: Array,
        base_model_lr: Array,
    ) -> tuple[
        OptimizationState,
        Array,
        OptimizationState,
        Array,
        Array,
        Array,
    ]:
        """Pure step implementation preserving the legacy per-step LR damping."""

        step = jnp.asarray(state.step, dtype=jnp.int32)
        # Before bf528da, production runs used ``initial_steps=0``.  The base
        # rates were therefore restored to their configured targets on every
        # step, with oscillation damping applied only to that step.  Carrying a
        # damped rate into the next step compounds reductions and changes the
        # optimisation trajectory.
        base_lr = jnp.asarray(base_lr, dtype=jnp.float32)
        base_model_lr = jnp.asarray(base_model_lr, dtype=jnp.float32)
        gradient_mask = optimizer._gradient_mask

        def loss_fn(params: Simulation_Parameters) -> tuple[Array, LossComponents]:
            losses = compute_loss(simulation, params, data_targets, indexes, loss_functions)
            return losses.total_train_loss, losses

        def scalar_loss_fn(params: Simulation_Parameters) -> Array:
            losses = compute_loss(simulation, params, data_targets, indexes, loss_functions)
            return losses.total_train_loss

        (loss_value, _), grads = jax.value_and_grad(
            loss_fn, allow_int=True, has_aux=True
        )(state.params)

        masked_grads = mask_gradients(grads, gradient_mask)
        previous_grads = state.gradients if state.gradients is not None else masked_grads
        grad_dot_product = jax.tree_util.tree_reduce(
            lambda x, y: x + y,
            jax.tree_util.tree_map(lambda a, b: jnp.vdot(a, b), previous_grads, masked_grads),
        )

        reduce_lr = optimizer.lr_adjustment & (grad_dot_product < 0) & (step > 1)
        new_lr = jax.lax.select(
            reduce_lr,
            base_lr / optimizer.plateau_denominator,
            base_lr,
        )
        new_model_lr = jax.lax.select(
            reduce_lr,
            base_model_lr / optimizer.plateau_denominator,
            base_model_lr,
        )

        scaled_grads = OptaxOptimizer._scale_gradients(masked_grads, new_lr, new_model_lr)
        updates, new_opt_state = optimizer.optimizer.update(
            scaled_grads,  # type: ignore[arg-type]
            state.opt_state,
            state.params,  # type: ignore[arg-type]
            value=loss_value,
            grad=scaled_grads,
            value_fn=scalar_loss_fn,
        )
        updated_params = optax.apply_updates(state.params, updates)  # type: ignore[arg-type]

        # The gradient is evaluated at ``state.params``, but snapshots retain
        # ``updated_params``.  Re-evaluate after applying the update so every
        # recorded loss describes the parameters stored beside it.
        updated_losses = compute_loss(
            simulation,
            updated_params,
            data_targets,
            indexes,
            loss_functions,
        )
        updated_loss_value = updated_losses.total_train_loss
        new_state = state.update(
            updated_params, new_opt_state, updated_losses, masked_grads
        )
        save_state = new_state.update(
            new_state.params,
            new_state.opt_state,
            updated_losses,
            masked_grads,
            step=new_state.step,
        )
        return (
            new_state,
            updated_loss_value,
            save_state,
            new_lr,
            new_model_lr,
            grad_dot_product,
        )

    @staticmethod
    def _step(
        optimizer: "OptaxOptimizer",
        state: OptimizationState,
        simulation: InitialisedSimulation,
        data_targets: tuple[
            ExpD_Dataloader | Model_Parameters | Output_Features | Array | Simulation_Parameters,
            ...,
        ],
        loss_functions: tuple[JaxEnt_Loss, ...],
        indexes: tuple[int, ...],
    ) -> tuple[OptimizationState, Array, OptimizationState]:
        """Python-loop step wrapper that stores dynamic LR state on optimizer."""
        (
            new_state,
            loss_value,
            save_state,
            new_lr,
            new_model_lr,
            _,
        ) = OptaxOptimizer._step_with_rates(
            optimizer=optimizer,
            state=state,
            simulation=simulation,
            data_targets=data_targets,
            loss_functions=loss_functions,
            indexes=indexes,
            lr=jnp.asarray(optimizer._current_lr, dtype=jnp.float32),
            model_lr=jnp.asarray(optimizer._current_model_lr, dtype=jnp.float32),
            base_lr=jnp.asarray(optimizer.learning_rate, dtype=jnp.float32),
            base_model_lr=jnp.asarray(
                optimizer.learning_rate * optimizer.model_parameters_lr_scale,
                dtype=jnp.float32,
            ),
        )

        if not isinstance(new_lr, jax.core.Tracer):
            optimizer._current_lr = float(new_lr)
        if not isinstance(new_model_lr, jax.core.Tracer):
            optimizer._current_model_lr = float(new_model_lr)
        return new_state, loss_value, save_state


def compute_loss(
    simulation: InitialisedSimulation,
    params: Simulation_Parameters,
    data_targets: tuple[
        ExpD_Dataloader | Model_Parameters | Output_Features | Array | Simulation_Parameters,
        ...,
    ],
    indexes: tuple[int, ...],
    loss_functions: tuple[JaxEnt_Loss, ...],
) -> LossComponents:
    """Compute and return loss components."""
    simulation, _ = simulation.forward(simulation, params, mutate=False)

    losses = [
        loss_fn(simulation, target, idx)
        for loss_fn, target, idx in zip(loss_functions, data_targets, indexes)
    ]
    train_losses, val_losses = map(jnp.array, zip(*losses))

    weights = simulation.params.forward_model_weights
    scaling = jnp.array(simulation.params.forward_model_scaling)
    scaled_train = train_losses * weights * scaling
    scaled_val = val_losses * weights * scaling

    chex.assert_equal_shape([train_losses, val_losses, weights, scaling])

    total_train = jnp.sum(scaled_train)
    total_val = jnp.sum(scaled_val)
    loss_components = LossComponents(
        train_losses=train_losses,
        val_losses=val_losses,
        scaled_train_losses=scaled_train,
        scaled_val_losses=scaled_val,
        total_train_loss=total_train,
        total_val_loss=total_val,
    )
    return loss_components
