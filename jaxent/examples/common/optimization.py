"""
Shared optimization/fitting functions for JAX-ENT example scripts.

Replaces 5+ near-identical ``run_optimise_*`` variants and the duplicated
``create_data_loaders`` / ``optimise_sweep`` functions from ``optimise_fn.py``.
"""

from __future__ import annotations

import json
import os
import hashlib
import math
import subprocess
import time
from typing import List, Literal, Mapping, Sequence, Tuple, cast

import jax
import jax.numpy as jnp
from jax import Array

from jaxent.src.custom_types.base import ForwardPass
from jaxent.src.custom_types.config import Optimisable_Parameters
from jaxent.src.custom_types.features import Output_Features
from jaxent.src.custom_types.HDX import HDX_peptide
from jaxent.src.data.loader import ExpD_Dataloader
from jaxent.src.interfaces.model import Model_Parameters
from jaxent.src.interfaces.simulation import Simulation_Parameters
import jaxent.src.interfaces.topology as pt
from jaxent.src.models.core import Simulation
from jaxent.src.models.HDX.BV.features import BV_input_features, uptake_BV_output_features
from jaxent.src.models.HDX.BV.forwardmodel import BV_model, BV_Model_Parameters
from jaxent.src.opt.base import InitialisedSimulation, JaxEnt_Loss, OptimizationHistory
from jaxent.src.opt.optimiser import OptaxOptimizer, OptimizationState
from jaxent.src.opt.run import _optimise, _optimise_pure
from jaxent.src.utils.hdf import save_optimization_history_to_file
from jaxent.src.utils.jit_fn import jit_Guard

from .config import ExperimentConfig, LossConfig, OptimizationConfig
from .losses import get_loss_function_by_name, maxent_convexKL_loss


def maxent_loss_weight(maxent_scaling: float) -> float:
    """Convert a positive user-facing MaxEnt scale to its KL loss weight."""
    scaling = float(maxent_scaling)
    if not math.isfinite(scaling) or scaling <= 0.0:
        raise ValueError("maxent_scaling must be finite and greater than zero")
    return 1.0 / scaling


def _build_loss_slot_weights(
    maxent_scaling: float, n_regularization_losses: int, bv_reg_scaling: float
) -> list[float]:
    """Return weights in loss-list order: data, MaxEnt, then BV regularizers."""
    return [1.0, maxent_loss_weight(maxent_scaling)] + [
        bv_reg_scaling
    ] * n_regularization_losses


# ---------------------------------------------------------------------------
# Data loader creation
# ---------------------------------------------------------------------------


def create_data_loaders(
    hdx_data: List[HDX_peptide],
    train_data: List[HDX_peptide],
    val_data: List[HDX_peptide],
    features: BV_input_features,
    feature_top: list[pt.Partial_Topology],
    cov_matrix: Array | None = None,
    normalize_sparse_map_rows: bool = False,
    residue_names: Mapping | None = None,
    allow_missing_residues: bool = False,
) -> ExpD_Dataloader:
    """Create data loaders for training and validation datasets.

    Identical across all 3 active copies of ``optimise_fn.py``.  The sparse-map
    options are forwarded to :meth:`ExpD_Dataloader.create_datasets`.
    """
    train_indices = [data.top.fragment_index for data in train_data]
    val_indices = [data.top.fragment_index for data in val_data]
    if cov_matrix is not None:
        print("\n=== Debug Info ===")
        print(f"Full covariance matrix shape: {cov_matrix.shape}")
        print(f"Train indices: {train_indices}")
        print(f"Val indices: {val_indices}")
        print(f"Number of train samples: {len(train_data)}")
        print(f"Number of val samples: {len(val_data)}")

    loader = ExpD_Dataloader(data=hdx_data, covariance_matrix=cov_matrix)
    loader.create_datasets(
        train_data=train_data,
        val_data=val_data,
        features=features,
        feature_topology=feature_top,
        normalize_sparse_map_rows=normalize_sparse_map_rows,
        residue_names=residue_names,
        allow_missing_residues=allow_missing_residues,
    )
    return loader


# ---------------------------------------------------------------------------
# EMA-based optimisation sweep (Consolidated to _optimise)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Unified run_optimization  (replaces 6+ run_optimise_ISO_TRI_BI_* variants)
# ---------------------------------------------------------------------------


def _data_frame_averaging_mode(forward_model, datapoints) -> str:
    """Frame-averaging mode of the forward pass(es) selected by the datapoints' keys.

    Falls back to "log_pf" when no pass for those keys defines a mode.  Several keys with different modes are
    reported joined by "+".
    """
    keys = {str(dp.key) for dp in datapoints}
    modes = sorted({
        str(getattr(fp, "frame_averaging_mode"))
        for key, fp in forward_model.forward.items()
        if str(key) in keys and hasattr(fp, "frame_averaging_mode")
    })
    return "+".join(modes) if modes else "log_pf"


@jit_Guard.test_isolation()
def run_optimization(
    train_data: List[HDX_peptide],
    val_data: List[HDX_peptide],
    prior_data: ExpD_Dataloader,
    features: BV_input_features,
    forward_model: BV_model,
    model_parameters: BV_Model_Parameters,
    feature_top: List[pt.Partial_Topology],
    convergence: List[float],
    loss_config: LossConfig,
    opt_config: OptimizationConfig | None = None,
    maxent_scaling: float = 1.0,
    n_steps: int = 10,
    name: str = "optimization_run",
    output_dir: str = "_optimise",
    learning_rate: float = 1e-1,
    ema_alpha: float = 0.5,
    forward_model_scaling: float = 100.0,
    cov_matrix: Array | None = None,
    model_parameters_lr_scale: float = 1.0,
    execution_mode: Literal["compiled", "python"] = "python",
    step_chunk_size: int = 100,
    reset_threshold_cooldown_on_oscillation: bool = True,
    lr_adjustment: bool = True,
    frame_average_impl: str = "tensordot",
    initial_frame_weights: Array | None = None,
    frame_regularizer: tuple[str, JaxEnt_Loss, object, float] | None = None,
    normalize_sparse_map_rows: bool = False,
    residue_names: Mapping | None = None,
    allow_missing_residues: bool = False,
    inner_step_size: float = 1.0,
    model_step_decay_steps: int | None = None,
    model_step_decay_final: float = 0.0,
    frame_step_decay_steps: int | None = None,
    frame_step_decay_final: float = 0.0,
    frame_group_ids=None,
    frame_group_masses=None,
    extra_frame_losses: Sequence[tuple[str, JaxEnt_Loss, object, float]] = (),
) -> None:
    """Single entry point replacing all ``run_optimise_ISO_TRI_BI_*`` variants.

    The ``loss_config`` determines:
    - Which primary loss function to use
    - Which regularisation losses and their weights
    - Whether to optimise BV model parameters
    - MaxEnt scaling factor

    When ``opt_config`` is provided, its fields override the corresponding
    keyword arguments.

    ``frame_regularizer=(name, loss, target, strength)`` replaces the MaxEnt
    slot, including its target and coefficient. The default retains MaxEnt.
    The native slot-weight normalization and optimizer are unchanged.

    ``normalize_sparse_map_rows``, ``residue_names`` and ``allow_missing_residues``
    are forwarded to :func:`create_data_loaders` and recorded in the saved config.

    ``frame_group_ids`` / ``frame_group_masses`` hold each frame group's total weight fixed during the fit
    (``OptaxOptimizer``; e.g. the shells of nested p0 constraint levels).  ``initial_frame_weights`` must carry
    those masses.

    ``extra_frame_losses`` appends loss slots ``(name, loss, target, weight)`` after the regularisation losses: each
    loss is called as ``loss(model, target, 0)`` and enters the total with slot weight ``weight`` (relative to the
    data slot's 1, before the usual slot-weight normalisation), e.g. a restraint on level populations.
    """
    run_start = time.time()
    # Apply OptimizationConfig overrides
    if opt_config is not None:
        n_steps = opt_config.n_steps
        learning_rate = opt_config.learning_rate
        ema_alpha = opt_config.ema_alpha
        step_chunk_size = opt_config.step_chunk_size
        reset_threshold_cooldown_on_oscillation = (
            opt_config.reset_threshold_cooldown_on_oscillation
        )
        lr_adjustment = opt_config.lr_adjustment
        frame_average_impl = opt_config.frame_average_impl
        forward_model_scaling = opt_config.forward_model_scaling
        model_parameters_lr_scale = opt_config.model_parameters_lr_scale
        inner_step_size = getattr(opt_config, "inner_step_size", 1.0)
        model_step_decay_steps = getattr(opt_config, "model_step_decay_steps", None)
        model_step_decay_final = getattr(opt_config, "model_step_decay_final", 0.0)
        frame_step_decay_steps = getattr(opt_config, "frame_step_decay_steps", None)
        frame_step_decay_final = getattr(opt_config, "frame_step_decay_final", 0.0)
        if opt_config.convergence_rates is not None:
            convergence = opt_config.convergence_rates
        if opt_config.covariance_matrix_path and cov_matrix is None:
            import numpy as np
            cov_data = np.load(opt_config.covariance_matrix_path)
            cov_matrix = jnp.array(cov_data[list(cov_data.keys())[0]])

    # Use loss_config maxent_scaling if set
    if loss_config.maxent_scaling != 1.0:
        maxent_scaling = loss_config.maxent_scaling

    # Build loss function list from config
    primary_loss = get_loss_function_by_name(loss_config.primary_loss)
    loss_fn_list: list[JaxEnt_Loss] = [primary_loss, maxent_convexKL_loss]
    if frame_regularizer is not None:
        _, frame_loss, _, frame_strength = frame_regularizer
        if not math.isfinite(frame_strength) or frame_strength < 0:
            raise ValueError("frame regularizer strength must be finite and nonnegative")
        loss_fn_list[1] = frame_loss
    data_targets_list: list = []
    indexes_list: list[int] = [0, 0]

    n_loss_slots = 2  # primary + maxent

    for reg in loss_config.regularization_losses:
        reg_loss = get_loss_function_by_name(reg["name"])
        loss_fn_list.append(reg_loss)
        indexes_list.append(0)
        n_loss_slots += 1
    for extra_name, extra_loss, _, extra_weight in extra_frame_losses:
        if not math.isfinite(extra_weight) or extra_weight < 0:
            raise ValueError(f"extra frame loss {extra_name}: weight must be finite and nonnegative")
        loss_fn_list.append(extra_loss)
        indexes_list.append(0)
        n_loss_slots += 1

    # Create data loaders
    loader = create_data_loaders(
        hdx_data=train_data + val_data,
        train_data=train_data,
        val_data=val_data,
        features=features,
        feature_top=feature_top,
        cov_matrix=cov_matrix,
        normalize_sparse_map_rows=normalize_sparse_map_rows,
        residue_names=residue_names,
        allow_missing_residues=allow_missing_residues,
    )

    n_frames = features.features_shape[1]

    # Build Simulation_Parameters
    n_reg = len(loss_config.regularization_losses)
    _fwd_weights = _build_loss_slot_weights(
        maxent_scaling, n_reg, loss_config.bv_reg_scaling
    )
    if frame_regularizer is not None:
        _fwd_weights[1] = frame_regularizer[3]
    _fwd_weights += [float(extra[3]) for extra in extra_frame_losses]

    _norm_fns = jnp.ones(n_loss_slots)
    if not loss_config.normalize_bv_reg and n_reg > 0:
        _norm_fns = _norm_fns.at[1 + n_reg].set(0.0)   # the last BV regulariser slot

    if initial_frame_weights is None:
        initial_weights = jnp.ones(n_frames) / n_frames
    else:
        initial_weights = jnp.asarray(initial_frame_weights)
        if initial_weights.shape != (n_frames,):
            raise ValueError(
                f"initial_frame_weights has shape {initial_weights.shape}; expected {(n_frames,)}"
            )
        if bool(jnp.any(initial_weights < 0)) or not bool(
            jnp.isclose(initial_weights.sum(), 1.0)
        ):
            raise ValueError("initial_frame_weights must be non-negative and sum to one")
    parameters = Simulation_Parameters.from_frame_weights(
        initial_weights,
        model_parameters=(model_parameters,),
        forward_model_weights=jnp.array(_fwd_weights),
        normalise_loss_functions=_norm_fns,
        forward_model_scaling=jnp.ones(n_loss_slots) * forward_model_scaling,
    )

    # Build data_to_fit tuple
    data_targets_list = [loader, parameters]
    if frame_regularizer is not None:
        data_targets_list[1] = frame_regularizer[2]
    if loss_config.regularization_losses:
        data_targets_list.append(parameters)
    data_targets_list += [extra[2] for extra in extra_frame_losses]

    # Create simulation
    sim = Simulation(
        input_features=(features,),
        forward_models=(forward_model,),
        params=parameters,
        frame_average_impl=frame_average_impl,
    )
    with jit_Guard(sim, cleanup_on_exit=True) as sim:
        sim.initialise()

        # Build optimizer with appropriate parameter masks
        partition_masks = set()
        if getattr(loss_config, "optimize_frame_weights", True):
            partition_masks.add(Optimisable_Parameters.frame_weights)
        if loss_config.optimize_bv_params:
            partition_masks.add(Optimisable_Parameters.model_parameters)
        if not partition_masks:
            raise ValueError("nothing to optimise: enable frame weights and/or BV parameters")

        optimizer_type = opt_config.optimizer if opt_config is not None else "adam"
        optimizer = OptaxOptimizer(
            learning_rate=learning_rate,
            parameter_partition_masks=partition_masks,
            clip_value=None,
            optimizer=optimizer_type,
            model_parameters_lr_scale=model_parameters_lr_scale,
            trainable_model_parameters=loss_config.trainable_model_parameters,
            lr_adjustment=lr_adjustment,
            inner_step_size=inner_step_size,
            model_step_decay_steps=model_step_decay_steps,
            model_step_decay_final=model_step_decay_final,
            frame_step_decay_steps=frame_step_decay_steps,
            frame_step_decay_final=frame_step_decay_final,
            frame_group_ids=frame_group_ids,
            frame_group_masses=frame_group_masses,
        )
        opt_state = optimizer.initialise(model=sim)

        # Run optimisation sweep
        optimise_fn = _optimise_pure if execution_mode == "compiled" else _optimise
        sim, optimizer = optimise_fn(
            _simulation=sim,
            data_to_fit=tuple(data_targets_list),
            n_steps=n_steps,
            tolerance=1e-10,
            convergence=convergence,
            indexes=indexes_list,
            loss_functions=loss_fn_list,
            opt_state=opt_state,
            optimizer=optimizer,
            ema_alpha=ema_alpha,
            chunk_size=step_chunk_size,
            reset_threshold_cooldown_on_oscillation=(
                reset_threshold_cooldown_on_oscillation
            ),
        )

        # Save results
        os.makedirs(output_dir, exist_ok=True)
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
        lockfile = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../../uv.lock")
        )
        try:
            with open(lockfile, "rb") as lockfile_handle:
                lockfile_hash = hashlib.sha256(lockfile_handle.read()).hexdigest()
        except OSError:
            lockfile_hash = "unknown"

        # Save the effective configuration, including provenance, alongside
        # every history.  This is deliberately resolved after the run so wall
        # time and backend/device information describe the actual execution.
        config_dict = {
            "loss_config": loss_config.__dict__,
            "opt_config": opt_config.__dict__ if opt_config is not None else {},
            "effective_settings": {
                "frame_regularizer": (
                    frame_regularizer[0] if frame_regularizer is not None else "maxent_convexKL_loss"
                ),
                "frame_regularizer_weight": _fwd_weights[1],
                "execution_mode": execution_mode,
                "frame_average_impl": frame_average_impl,
                # Record the mode of the forward pass(es) the data actually use (keyed by the datapoint
                # m_key); the first pass in the model dict is HDX_resPF, so reading it would always report
                # log_pf for peptide-uptake fits.
                "frame_averaging_mode": _data_frame_averaging_mode(
                    forward_model, list(train_data) + list(val_data)
                ),
                "normalize_sparse_map_rows": normalize_sparse_map_rows,
                "allow_missing_residues": allow_missing_residues,
                "lr_adjustment": lr_adjustment,
                "step_chunk_size": step_chunk_size,
                "reset_threshold_cooldown_on_oscillation": (
                    reset_threshold_cooldown_on_oscillation
                ),
                "learning_rate": learning_rate,
                "inner_step_size": inner_step_size,
                "model_step_decay_steps": model_step_decay_steps,
                "model_step_decay_final": model_step_decay_final,
                "frame_step_decay_steps": frame_step_decay_steps,
                "frame_step_decay_final": frame_step_decay_final,
                "frame_group_masses": (None if frame_group_masses is None
                                       else [float(x) for x in frame_group_masses]),
                "extra_frame_losses": [{"name": e[0], "weight": float(e[3])} for e in extra_frame_losses],
                "optimizer": optimizer_type,
                "optimize_frame_weights": bool(getattr(loss_config, "optimize_frame_weights", True)),
                "optimize_bv_params": bool(loss_config.optimize_bv_params),
                "initial_frame_weights": (
                    "uniform" if initial_frame_weights is None else "user_supplied"
                ),
                "timepoints": (
                    jnp.asarray(model_parameters.timepoints).reshape(-1).tolist()
                    if hasattr(model_parameters, "timepoints")
                    else None
                ),
            },
            "runtime": {
                "commit": commit,
                "lockfile_sha256": lockfile_hash,
                "jax_version": jax.__version__,
                "jaxlib_version": getattr(jax.lib, "__version__", "unknown"),
                "backend": jax.default_backend(),
                "device_count": jax.device_count(),
                "devices": [str(device) for device in jax.devices()],
                "wall_time_seconds": time.time() - run_start,
            },
        }
        
        config_path = os.path.join(output_dir, f"{name}_config.json")
        with open(config_path, "w") as f:
            json.dump(
                config_dict, 
                f, 
                indent=2, 
                sort_keys=True, 
                default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
            )
            
        # 2. Save HDF5 Histories
        output_path = os.path.join(output_dir, f"{name}_results.hdf5")
        save_optimization_history_to_file(filename=output_path, history=optimizer.history)


# ---------------------------------------------------------------------------
# BV_uptake_ForwardPass_frames (used in process_optimisation_results.py)
# ---------------------------------------------------------------------------


class BV_uptake_ForwardPass_frames(
    ForwardPass[BV_input_features, uptake_BV_output_features, BV_Model_Parameters]
):
    """Per-frame uptake forward pass (not frame-averaged).

    Used in ``process_optimisation_results.py`` to compute per-frame predictions
    that can be reweighted later. Identical across 3 active copies.
    """

    def __call__(
        self, input_features: BV_input_features, parameters: BV_Model_Parameters
    ) -> uptake_BV_output_features:
        bc, bh = parameters.bv_bc, parameters.bv_bh
        heavy_contacts = jnp.asarray(input_features.heavy_contacts)
        acceptor_contacts = jnp.asarray(input_features.acceptor_contacts)
        kints = jnp.asarray(input_features.k_ints)
        time_points = jnp.asarray(parameters.timepoints).reshape(-1)

        log_pf = (bc * heavy_contacts) + (bh * acceptor_contacts)
        pf = jnp.exp(log_pf)

        def compute_uptake_for_timepoint(timepoint):
            kints_reshaped = kints.reshape(-1, 1)
            uptake = 1 - jnp.exp(-kints_reshaped * timepoint / pf)
            return uptake

        uptake_per_timepoint = jax.vmap(compute_uptake_for_timepoint)(time_points)
        return uptake_BV_output_features(uptake_per_timepoint)
