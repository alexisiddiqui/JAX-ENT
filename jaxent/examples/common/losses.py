"""
Example-specific loss functions pinned as a stability layer.

These functions are used by the example fitting scripts. They are either
re-exported from the core library or defined here to decouple examples from
future core library changes.

A ``LOSS_REGISTRY`` dict maps string names (used in YAML configs) to the
actual loss callables.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxent.src.opt.base import JaxEnt_Loss
from .moprp_weighted_loss import (
    hdx_uptake_inv_sd_MSE_loss,
    hdx_uptake_inv_variance_MSE_loss,
    hdx_uptake_moprp_raw_weighted_MSE_loss,
)

# Core library losses (re-exported for stability)
from jaxent.src.opt.losses import (
    hdx_pf_l2_loss,
    hdx_uptake_eye_MSE_loss,
    hdx_uptake_MAE_loss_vectorized,
    hdx_uptake_sigma_MSE_loss,
    maxent_convexKL_loss,
    maxent_L2_loss,
    model_params_L1_loss,
    model_params_L2_loss,
    hdx_uptake_mean_centred_eye_MSE_loss
)

def maxent_reverse_KL_logp0_loss(model, log_p0, prediction_index):
    """KL(w || p0) = sum_i w_i (log w_i - log p0_i) for the frame-weight simplex w.

    The reference enters as ``log_p0`` (shape ``(n_frames,)``, normalised in log
    space) so that frames with p0 = 0 (log p0 very negative but finite) stay
    finite.  ``w`` is taken as ``log_softmax`` of the optimiser's frame logits,
    i.e. exactly the simplex the forward pass uses.  This is the direction used
    by the MoPrP recovery-gulf study (docs/recovery_gulf_20261103/selgci,
    ``q0_common.fit``); ``maxent_convexKL_loss`` is the opposite direction
    KL(p0 || w).  Intended for ``run_optimization(frame_regularizer=(name, this,
    log_p0, 1/S))``.  Returns ``(loss, loss)`` (no train/val split).
    """
    log_w = jax.nn.log_softmax(model.params.frame_weight_logits)
    loss = jnp.sum(jnp.exp(log_w) * (log_w - jnp.asarray(log_p0)))
    return loss, loss


def maxent_reverse_KL_lagrangian_loss(model, potential, prediction_index):
    """Fixed-multiplier MaxEnt Lagrangian KL(w || uniform) - sum_i w_i phi_i on the frame-weight simplex.

    ``potential`` is the per-frame Lagrangian term phi_i = sum_s lambda_s o_{s,i} (shape ``(n_frames,)``) of a
    MaxEnt reference p0_i = exp(phi_i) / Z built on the uniform ensemble, with the multipliers lambda held fixed.
    Since log p0_i = phi_i - log Z, this equals ``maxent_reverse_KL_logp0_loss`` with that p0 minus the constant
    log Z: the same objective and gradient, written as the uniform KL plus the Lagrangian term.  Compute phi in
    float64 before casting (opposing large multipliers cancel).  Returns ``(loss, loss)``.
    """
    log_w = jax.nn.log_softmax(model.params.frame_weight_logits)
    w = jnp.exp(log_w)
    loss = jnp.sum(w * (log_w + jnp.log(log_w.shape[0]))) - jnp.sum(w * jnp.asarray(potential))
    return loss, loss


def level_logit_gaussian_loss(model, packed, prediction_index):
    """Gaussian restraint on ensemble level populations, in logit (free-energy) space.

    ``packed`` is ``(n_levels, n_frames + 2)``: columns ``[:n_frames]`` are 0/1 level indicators O_k (frame i is
    open at level k), column ``-2`` the target logit(t_k) and column ``-1`` its standard deviation in logit units.
    With m_k = sum_i w_i O_{k,i} the loss is sum_k (logit m_k - logit t_k)^2 / (2 sigma_k^2).  For an opening
    free energy dG_k = -RT logit(m_k), a measured dG_k* +- sigma_dG is the target logit -dG_k*/RT with sigma
    sigma_dG/RT, so the loss is the Gaussian negative log-likelihood of the measured free energies.  Use as an
    ``extra_frame_losses`` term of ``run_optimization``; returns ``(loss, loss)``.
    """
    packed = jnp.asarray(packed)
    w = jax.nn.softmax(model.params.frame_weight_logits)
    m = packed[:, :-2] @ w
    z = (jnp.log(m) - jnp.log1p(-m) - packed[:, -2]) / packed[:, -1]
    loss = 0.5 * jnp.sum(z**2)
    return loss, loss


# Alias for backward compatibility with example scripts
hdx_uptake_mean_centred_MSE_loss = hdx_uptake_mean_centred_eye_MSE_loss
hdx_uptake_MSE_loss = hdx_uptake_eye_MSE_loss


# ---------------------------------------------------------------------------
def hdx_pf_sigma_l2_loss(model, dataset, prediction_index):
    """Precision-weighted L2 loss on residue ln PF (the residue-PF analogue of hdx_uptake_sigma_MSE_loss).

    Uses the dataloader's per-split precision matrix W (trace-normalised by the loader, trace(W) == n), so the
    loss is r^T W r / n with r = mapped prediction - target; W = I reduces exactly to hdx_pf_l2_loss.
    """
    from jaxent.src.data.splitting.sparse_map import apply_sparse_mapping

    pred_all = jnp.asarray(model.outputs[prediction_index].log_Pf).reshape(-1)

    def one(split):
        r = apply_sparse_mapping(split.residue_feature_ouput_mapping, pred_all) - split.y_true.reshape(-1)
        W = split.covariance_matrix
        if W is None:
            return jnp.mean(r ** 2)
        return jnp.dot(r, jnp.dot(W, r)) / r.shape[0]

    return one(dataset.train), one(dataset.val)


# Registry: string name → callable (for YAML config lookup)
# ---------------------------------------------------------------------------

LOSS_REGISTRY: dict[str, JaxEnt_Loss] = {
    "hdx_uptake_inv_sd_MSE_loss": hdx_uptake_inv_sd_MSE_loss,
    "hdx_uptake_inv_variance_MSE_loss": hdx_uptake_inv_variance_MSE_loss,
    "hdx_uptake_moprp_raw_weighted_MSE_loss": hdx_uptake_moprp_raw_weighted_MSE_loss,
    # Primary data-fit losses
    "hdx_pf_l2_loss": hdx_pf_l2_loss,
    "hdx_pf_sigma_l2_loss": hdx_pf_sigma_l2_loss,
    "hdx_uptake_mean_centred_MSE_loss": hdx_uptake_mean_centred_MSE_loss,
    "hdx_uptake_eye_MSE_loss": hdx_uptake_eye_MSE_loss,
    "hdx_uptake_MSE_loss": hdx_uptake_MSE_loss,
    "hdx_uptake_sigma_MSE_loss": hdx_uptake_sigma_MSE_loss,
    "hdx_uptake_MAE_loss_vectorized": hdx_uptake_MAE_loss_vectorized,
    # Regularisation losses
    "maxent_convexKL_loss": maxent_convexKL_loss,
    "maxent_L2_loss": maxent_L2_loss,
    "maxent_reverse_KL_logp0_loss": maxent_reverse_KL_logp0_loss,
    "model_params_L1_loss": model_params_L1_loss,
    "model_params_L2_loss": model_params_L2_loss,
}


def get_loss_function_by_name(name: str) -> JaxEnt_Loss:
    """Look up a loss function by its string name.

    Raises ``KeyError`` with available names if *name* is not found.
    """
    if name not in LOSS_REGISTRY:
        available = ", ".join(sorted(LOSS_REGISTRY.keys()))
        raise KeyError(f"Unknown loss function '{name}'. Available: {available}")
    return LOSS_REGISTRY[name]
