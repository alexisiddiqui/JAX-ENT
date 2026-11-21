"""common.losses.level_logit_gaussian_loss: Gaussian restraint on level populations in free-energy units."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from jaxent.examples.common.losses import level_logit_gaussian_loss

RT = 1.98720425864083e-3*298.15


def _model(logits):
    return SimpleNamespace(params=SimpleNamespace(frame_weight_logits=jnp.asarray(logits, jnp.float32)))


def _pack(O, dG_target, sigma_dG):
    t = np.exp(-np.asarray(dG_target)/RT)
    t = t/(1+t)                                    # p_open of a two-state opening with free energy dG
    logit_t = np.log(t)-np.log1p(-t)
    return np.concatenate([np.asarray(O, float), logit_t[:, None], (np.asarray(sigma_dG)/RT)[:, None]], axis=1)


def test_value_is_the_free_energy_gaussian_nll():
    rng = np.random.default_rng(1)
    O = np.array([[1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0]], float)   # nested: level 2 open => level 1 open
    logits = rng.normal(size=6)
    w = np.exp(logits)/np.exp(logits).sum()
    dG_t, sig = np.array([2.2, 3.1]), np.array([0.2, 0.5])
    loss, again = level_logit_gaussian_loss(_model(logits), jnp.asarray(_pack(O, dG_t, sig), jnp.float32), 0)
    m = O @ w
    dG = -RT*(np.log(m)-np.log1p(-m))
    np.testing.assert_allclose(float(loss), 0.5*np.sum(((dG-dG_t)/sig)**2), rtol=1e-5)
    assert float(loss) == float(again)


def test_zero_and_stationary_at_the_target():
    O = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    w = np.array([0.02, 0.005, 0.5, 0.475])
    m = O @ w
    packed = np.concatenate([O, (np.log(m)-np.log1p(-m))[:, None], np.array([[0.3], [0.8]])], axis=1)
    f = lambda lg: level_logit_gaussian_loss(_model(lg), jnp.asarray(packed, jnp.float32), 0)[0]
    lg = jnp.log(jnp.asarray(w, jnp.float32))
    assert abs(float(f(lg))) < 1e-8
    np.testing.assert_allclose(np.asarray(jax.grad(f)(lg)), 0.0, atol=1e-5)
