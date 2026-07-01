import numpy as np
import pytest

from lisa_noise.unmodelled.compute_covariance import (
    UnmodelledNoiseModel,
    covariance_from_result,
)
from lisa_noise.unmodelled.prior import build_bounds, smooth_psd_estimate

# Per-null uniform prior blocks (f0, Q, amplitude), distinct frequency ranges.
NULL_PRIORS = [
    {"f0": [2e-2, 4e-2], "q": [0.5, 5.0], "amplitude": [0.0, 0.95]},
    {"f0": [5e-2, 7e-2], "q": [0.5, 5.0], "amplitude": [0.0, 0.95]},
]
ASD_RANGE = (1e-20, 1e-5)


@pytest.fixture
def science_freq():
    return np.geomspace(1e-4, 1e-1, 300)


@pytest.fixture
def model(science_freq):
    return UnmodelledNoiseModel(
        science_freq, 5e-5, 1e-1, n_knots=10, n_ghosts=6, n_lorentz=len(NULL_PRIORS)
    )


@pytest.fixture
def x0(model):
    _, start, _ = build_bounds(model, ASD_RANGE, NULL_PRIORS)
    return start


# ── UnmodelledNoiseModel ──────────────────────────────────────────────────────


class TestUnmodelledNoiseModel:
    def test_param_count(self, model):
        # 16 knots × (3 diag + 3 cross-re + 3 cross-im) + 3 channels × 2 nulls × 3
        assert model.n_params == 9 * 16 + 3 * len(NULL_PRIORS) * 3

    def test_output_shape(self, model, x0, science_freq):
        assert model(science_freq, x0).shape == (len(science_freq), 3, 3)

    def test_hermitian(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert np.allclose(C, np.conj(np.transpose(C, (0, 2, 1))))

    def test_diagonal_real_positive(self, model, x0, science_freq):
        diag = np.diagonal(model(science_freq, x0), axis1=1, axis2=2)
        assert np.allclose(diag.imag, 0)
        assert np.all(diag.real > 0)

    def test_cross_spectra_complex(self, model, x0, science_freq):
        # off-diagonals carry an imaginary part (unless cross knots are all zero)
        x = x0.copy()
        nk = model.n_knot_total
        x[6 * nk : 9 * nk] = 1e-40  # set cross imag knots nonzero
        C = model(science_freq, x)
        assert np.abs(C[:, 0, 1].imag).max() > 0

    def test_finite(self, model, x0, science_freq):
        assert np.isfinite(model(science_freq, x0)).all()

    def test_larger_knots_give_larger_autopsds(self, model, x0, science_freq):
        x1 = x0.copy()
        x1[: 3 * model.n_knot_total] += 1.0  # raise all diagonal knots
        d0 = np.diagonal(model(science_freq, x0), axis1=1, axis2=2).real
        d1 = np.diagonal(model(science_freq, x1), axis1=1, axis2=2).real
        assert np.all(d1 > d0)


# ── Prior (build_bounds) ──────────────────────────────────────────────────────


class TestBuildBounds:
    def test_shapes_and_names(self, model):
        (lb, ub), start, names = build_bounds(model, ASD_RANGE, NULL_PRIORS)
        assert len(lb) == len(ub) == len(start) == len(names) == model.n_params
        assert len(set(names)) == len(names)
        assert np.all(start >= lb) and np.all(start <= ub)

    def test_broad_diagonal_midpoint(self, model):
        # broad diagonal x0 sits at the PSD geometric mean of [asd_min², asd_max²]
        _, start, _ = build_bounds(model, ASD_RANGE, NULL_PRIORS)
        expected = np.exp(0.5 * (2 * np.log(ASD_RANGE[0]) + 2 * np.log(ASD_RANGE[1])))
        assert np.exp(start[0]) == pytest.approx(expected)

    def test_welch_anchors_diagonal(self, model, science_freq):
        psd = np.full((len(science_freq), 3), 1e-38)
        (_, ub), start, _ = build_bounds(
            model, ASD_RANGE, NULL_PRIORS, welch_psd=psd, freq=science_freq,
            welch_factor=1000.0,
        )
        # diagonal x0 anchored on log(welch PSD); box is ± log(factor)
        assert np.exp(start[0]) == pytest.approx(1e-38, rel=1e-6)
        assert ub[0] - start[0] == pytest.approx(np.log(1000.0))

    def test_per_null_f0_distinct(self, model):
        _, start, names = build_bounds(model, ASD_RANGE, NULL_PRIORS)
        f0s = [start[names.index(f"X_null{k}_f0")] for k in range(len(NULL_PRIORS))]
        assert f0s[0] != f0s[1]  # nulls placed at their own frequency ranges


def test_smooth_psd_estimate_shape(science_freq):
    data = np.ones((len(science_freq), 3)) + 1j * np.ones((len(science_freq), 3))
    psd = smooth_psd_estimate(data, delta_t=5.0, n_samples=1000)
    assert psd.shape == (len(science_freq), 3)
    assert np.all(psd > 0)


# ── reconstruction ────────────────────────────────────────────────────────────


def test_covariance_from_result_roundtrip(model, x0, science_freq):
    from lisa_noise.types import PipelineResult

    _, _, names = build_bounds(model, ASD_RANGE, NULL_PRIORS)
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
                "n_lorentz": len(NULL_PRIORS),
            }
        },
    )
    C = covariance_from_result(result, science_freq)
    assert np.allclose(C, model(science_freq, x0))


# ── JAX model: same result as numpy ───────────────────────────────────────────


jax = pytest.importorskip("jax")


def test_jax_matches_numpy(model, x0, science_freq):
    from lisa_noise.unmodelled.compute_covariance import UnmodelledNoiseModelJax

    jmodel = UnmodelledNoiseModelJax(
        science_freq, 5e-5, 1e-1, n_knots=10, n_ghosts=6, n_lorentz=len(NULL_PRIORS)
    )
    C_np = model(science_freq, x0)
    C_jax = np.asarray(jmodel(science_freq, x0))
    assert np.allclose(C_np, C_jax, rtol=1e-8, atol=1e-50)


def test_jax_differentiable(x0, science_freq):
    import jax.numpy as jnp
    from lisa_noise.unmodelled.compute_covariance import UnmodelledNoiseModelJax

    jmodel = UnmodelledNoiseModelJax(
        science_freq, 5e-5, 1e-1, n_knots=10, n_ghosts=6, n_lorentz=len(NULL_PRIORS)
    )
    grad = jax.grad(lambda p: jnp.real(jnp.sum(jmodel(science_freq, p))))(
        jnp.asarray(x0)
    )
    assert np.all(np.isfinite(np.asarray(grad)))
