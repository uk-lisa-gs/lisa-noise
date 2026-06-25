import numpy as np
import pytest

from lisa_noise.unmodelled.compute_covariance import (
    COMPONENTS,
    UnmodelledNoiseModel,
    covariance_from_result,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

# Per-null uniform prior ranges: [f0, Q, x_low, x_high, amplitude].
PARAM_MAP = [
    [[2e-2, 4e-2], [0.1, 5.0], [1e-2, 3e-2], [3e-2, 5e-2], [0.0, 1.0]],
    [[5e-2, 7e-2], [0.1, 5.0], [4e-2, 6e-2], [6e-2, 8e-2], [0.0, 1.0]],
]


@pytest.fixture
def science_freq():
    return np.geomspace(1e-4, 1e-1, 300)


@pytest.fixture
def model(science_freq):
    return UnmodelledNoiseModel(
        science_freq, 5e-5, 1e-1, n_knots=10, n_ghosts=6, n_lorentz=len(PARAM_MAP)
    )


@pytest.fixture
def x0(model):
    """Prior-midpoint parameter vector (knots then Lorentzian params per null)."""
    knot_mid = 0.5 * (np.log(1e-20) + np.log(1e-5))
    per_comp = []
    per_comp += [knot_mid] * model.n_knot_total
    for ranges in PARAM_MAP:
        per_comp += [0.5 * (lo + hi) for lo, hi in ranges]
    return np.tile(per_comp, len(COMPONENTS))


# ── UnmodelledNoiseModel ──────────────────────────────────────────────────────


class TestUnmodelledNoiseModel:
    def test_param_layout(self, model):
        # 10 in-band + 6 ghost knots, plus 4 params per null
        assert model.n_knot_total == 16
        assert model.n_per_component == 16 + 5 * len(PARAM_MAP)

    def test_output_shape(self, model, x0, science_freq):
        assert model(science_freq, x0).shape == (len(science_freq), 3, 3)

    def test_x0_length(self, model, x0):
        assert x0.size == 6 * model.n_per_component

    def test_hermitian(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert np.allclose(C, np.conj(np.transpose(C, (0, 2, 1))))

    def test_diagonal_real_positive(self, model, x0, science_freq):
        diag = np.diagonal(model(science_freq, x0), axis1=1, axis2=2)
        assert np.allclose(diag.imag, 0)
        assert np.all(diag.real > 0)

    def test_offdiagonal_real(self, model, x0, science_freq):
        assert np.allclose(model(science_freq, x0).imag, 0)

    def test_finite(self, model, x0, science_freq):
        assert np.isfinite(model(science_freq, x0)).all()

    def test_larger_knots_give_larger_autopsds(self, model, x0, science_freq):
        x1 = x0.copy()
        per, nk = model.n_per_component, model.n_knot_total
        for c, comp in enumerate(COMPONENTS):
            if comp in ("xx", "yy", "zz"):
                x1[c * per : c * per + nk] += 1.0
        d0 = np.diagonal(model(science_freq, x0), axis1=1, axis2=2).real
        d1 = np.diagonal(model(science_freq, x1), axis1=1, axis2=2).real
        assert np.all(d1 > d0)

    def test_larger_amplitude_gives_deeper_notch(self, model, x0, science_freq):
        # amplitude is the last of the 5 params in each null block.
        per, nlor, nk = model.n_per_component, model.n_lorentz, model.n_knot_total

        def set_amp(value):
            x = x0.copy()
            for c in range(len(COMPONENTS)):
                for k in range(nlor):
                    x[c * per + nk + 5 * k + 4] = value
            return x

        d_off = np.diagonal(model(science_freq, set_amp(0.0)), axis1=1, axis2=2).real
        d_on = np.diagonal(model(science_freq, set_amp(1.0)), axis1=1, axis2=2).real
        # A bigger amplitude deepens the notch: lower minimum and less total
        # power per auto-PSD. (Pointwise monotonicity doesn't hold because the
        # Savitzky-Golay smoothing rings slightly at the sharper band edges.)
        for comp in ("xx", "yy", "zz"):
            j = COMPONENTS.index(comp)
            assert d_on[:, j].min() < d_off[:, j].min()
            assert d_on[:, j].sum() < d_off[:, j].sum()


# ── reconstruction ────────────────────────────────────────────────────────────


def test_covariance_from_result_roundtrip(model, x0, science_freq):
    from lisa_noise.types import PipelineResult

    labels = ("f0", "q", "xlow", "xhigh", "amp")
    names = []
    for comp in COMPONENTS:
        names += [f"{comp}_knot_{i}" for i in range(model.n_knot_total)]
        for k in range(model.n_lorentz):
            names += [f"{comp}_{lab}_{k}" for lab in labels]

    result = PipelineResult(
        schema_version="1",
        model_name="unmodelled",
        segment_idx=0,
        method="mcmc",
        science_band=[1e-4, 1e-1],
        param_names=names,
        mle={n: float(v) for n, v in zip(names, x0)},
        geometry={"t0": 0.0, "ltts": np.full(6, 8.3)},
        extras={
            "model": {
                "minimum": 5e-5,
                "maximum": 1e-1,
                "n_knots": 10,
                "n_ghosts": 6,
                "n_lorentz": len(PARAM_MAP),
                "alpha": 0.7,
                "smoothing_window": 5,
                "smoothing_poly": 2,
            }
        },
    )
    C = covariance_from_result(result, science_freq)
    assert np.allclose(C, model(science_freq, x0))


# ── JAX model equivalence ─────────────────────────────────────────────────────


jax = pytest.importorskip("jax")


def _jax_model(science_freq):
    from lisa_noise.unmodelled.compute_covariance_jax import UnmodelledNoiseModelJax

    return UnmodelledNoiseModelJax(
        science_freq, 5e-5, 1e-1, n_knots=10, n_ghosts=6, n_lorentz=len(PARAM_MAP)
    )


class TestUnmodelledNoiseModelJax:
    def test_matches_numpy_at_x0(self, model, x0, science_freq):
        jmodel = _jax_model(science_freq)
        C_np = model(science_freq, x0)
        C_jax = np.asarray(jmodel(science_freq, x0))
        assert np.allclose(C_np, C_jax, rtol=1e-8, atol=1e-12)

    def test_matches_numpy_random_params(self, model, x0, science_freq):
        rng = np.random.default_rng(0)
        jmodel = _jax_model(science_freq)
        per, nk, nlor = model.n_per_component, model.n_knot_total, model.n_lorentz
        for _ in range(5):
            x = x0.copy()
            for c in range(len(COMPONENTS)):
                # Perturb knot values (in natural-log magnitude)...
                x[c * per : c * per + nk] += rng.normal(0, 1.0, nk)
                # ...and the per-null amplitudes (the 5th param in each block).
                for k in range(nlor):
                    x[c * per + nk + 5 * k + 4] = rng.uniform(0.0, 1.0)
            C_np = model(science_freq, x)
            C_jax = np.asarray(jmodel(science_freq, x))
            assert np.allclose(C_np, C_jax, rtol=1e-7, atol=1e-12)

    def test_differentiable(self, model, x0, science_freq):
        import jax.numpy as jnp

        jmodel = _jax_model(science_freq)

        def scalar(p):
            return jnp.real(jnp.sum(jmodel(science_freq, p)))

        g = jax.grad(scalar)(jnp.asarray(x0))
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.asarray(g).shape == x0.shape
