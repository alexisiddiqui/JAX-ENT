"""maxent_reverse_KL_lagrangian_loss = KL(w || u) - lambda.<O>_w equals KL(w || p0) + const (p0 ∝ exp(lambda.O))."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from jaxent.examples.common.losses import maxent_reverse_KL_lagrangian_loss, maxent_reverse_KL_logp0_loss


def _model(logits):
    return SimpleNamespace(params=SimpleNamespace(frame_weight_logits=logits))


def _setup(lam, n=40, seed=0):
    rng = np.random.default_rng(seed)
    O = (rng.random((len(lam), n)) < 0.3).astype(float)
    phi = np.asarray(lam, float) @ O
    z = -np.log(n) + phi
    logp0 = z - logsumexp(z)
    return phi, logp0, float(logsumexp(z)), rng


def test_lagrangian_equals_kl_to_p0_up_to_log_z():
    phi, logp0, log_z, rng = _setup([-1.8, 1.0, 0.4])
    for _ in range(5):
        logits = jnp.asarray(rng.normal(size=len(phi)), dtype=jnp.float32)
        lag, _ = maxent_reverse_KL_lagrangian_loss(_model(logits), jnp.asarray(phi, jnp.float32), 0)
        kl, _ = maxent_reverse_KL_logp0_loss(_model(logits), jnp.asarray(logp0, jnp.float32), 0)
        np.testing.assert_allclose(float(lag), float(kl) - log_z, rtol=0, atol=1e-5)


def test_lagrangian_gradient_matches_kl_to_p0():
    phi, logp0, _, rng = _setup([-1.8, 1.0, 0.4], seed=1)
    logits = jnp.asarray(rng.normal(size=len(phi)), dtype=jnp.float32)
    g_lag = jax.grad(lambda x: maxent_reverse_KL_lagrangian_loss(_model(x), jnp.asarray(phi, jnp.float32), 0)[0])(logits)
    g_kl = jax.grad(lambda x: maxent_reverse_KL_logp0_loss(_model(x), jnp.asarray(logp0, jnp.float32), 0)[0])(logits)
    np.testing.assert_allclose(np.asarray(g_lag), np.asarray(g_kl), rtol=0, atol=1e-5)


def test_lagrangian_minimum_at_p0_and_zero_lambda_is_uniform_kl():
    phi, logp0, log_z, _ = _setup([-1.8, 1.0, 0.4], seed=2)
    at_p0, _ = maxent_reverse_KL_lagrangian_loss(_model(jnp.asarray(logp0, jnp.float32)), jnp.asarray(phi, jnp.float32), 0)
    np.testing.assert_allclose(float(at_p0), -log_z, atol=1e-5)          # KL(p0 || p0) = 0
    logits = jnp.asarray(np.linspace(-1, 1, len(phi)), jnp.float32)
    zero, _ = maxent_reverse_KL_lagrangian_loss(_model(logits), jnp.zeros(len(phi), jnp.float32), 0)
    unif, _ = maxent_reverse_KL_logp0_loss(_model(logits), jnp.full(len(phi), -np.log(len(phi)), jnp.float32), 0)
    np.testing.assert_allclose(float(zero), float(unif), atol=1e-6)
