import numpy as np
import pytest

from lisa_noise.unmodelled.knots import COMPONENTS, build_xyz_knots
from lisa_noise.unmodelled.compute_covariance import (
    UnmodelledNoiseModel,
    covariance_from_result,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def science_freq():
    return np.geomspace(1e-4, 1e-1, 300)


@pytest.fixture
def ltts():
    return np.full(6, 8.3)  # seconds — approximate LISA light travel time


@pytest.fixture
def knots(ltts):
    return build_xyz_knots(ltts, science_band=(1e-4, 1e-1), n_knots=10)


@pytest.fixture
def model(science_freq, knots):
    return UnmodelledNoiseModel(science_freq, knots)


@pytest.fixture
def x0(knots):
    free = ~knots["ghost_mask"]
    return np.concatenate(
        [knots["components"][c]["log10_value"][free] for c in COMPONENTS]
    )


# ── build_xyz_knots ───────────────────────────────────────────────────────────


class TestBuildXyzKnots:
    def test_keys(self, knots):
        assert set(knots) == {
            "knot_log_freq",
            "ghost_mask",
            "components",
            "lorentz_flat",
            "n_lorentz",
        }
        assert set(knots["components"]) == set(COMPONENTS)

    def test_ghost_knots_outside_band(self, knots):
        f = 10.0 ** knots["knot_log_freq"]
        ghost_f = f[knots["ghost_mask"]]
        assert np.all((ghost_f < 1e-4) | (ghost_f > 1e-1))

    def test_lorentz_flat_shape(self, knots):
        assert knots["lorentz_flat"].size == 4 * knots["n_lorentz"]

    def test_nulls_in_band(self, knots):
        # one Lorentzian per TDI null k / 2L inside the band (k=1 -> ~0.06 Hz)
        assert knots["n_lorentz"] >= 1
        f0 = knots["lorentz_flat"].reshape(-1, 4)[:, 0]
        assert np.all((f0 > np.log10(1e-4)) & (f0 < np.log10(1e-1)))

    def test_cross_negative_sign(self, knots):
        for c in ("xx", "yy", "zz"):
            assert knots["components"][c]["sign"] == 1.0
        for c in ("xy", "yz", "xz"):
            assert knots["components"][c]["sign"] == -1.0


# ── UnmodelledNoiseModel ──────────────────────────────────────────────────────


class TestUnmodelledNoiseModel:
    def test_output_shape(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert C.shape == (len(science_freq), 3, 3)

    def test_n_params(self, model, x0):
        # 6 components, each with n_free knots
        assert x0.size == 6 * model.n_free

    def test_hermitian(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert np.allclose(C, np.conj(np.transpose(C, (0, 2, 1))))

    def test_diagonal_real_positive(self, model, x0, science_freq):
        C = model(science_freq, x0)
        diag = np.diagonal(C, axis1=1, axis2=2)
        assert np.allclose(diag.imag, 0)
        assert np.all(diag.real > 0)

    def test_positive_definite(self, model, x0, science_freq):
        C = model(science_freq, x0)
        eig = np.linalg.eigvalsh(C)
        assert np.all(eig > 0)

    def test_offdiagonal_real(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert np.allclose(C.imag, 0)

    def test_larger_params_give_larger_autopsds(self, model, x0, science_freq):
        diag_low = np.diagonal(model(science_freq, x0), axis1=1, axis2=2).real
        diag_high = np.diagonal(model(science_freq, x0 + 1.0), axis1=1, axis2=2).real
        assert np.all(diag_high > diag_low)

    def test_finite(self, model, x0, science_freq):
        assert np.isfinite(model(science_freq, x0)).all()


# ── reconstruction ────────────────────────────────────────────────────────────


class TestCovarianceFromResult:
    def test_roundtrip(self, model, x0, science_freq, knots):
        from lisa_noise.types import PipelineResult

        free = ~knots["ghost_mask"]
        names = [f"{c}_{i}" for c in COMPONENTS for i in range(int(free.sum()))]
        extras = {
            "knot_log_freq": np.asarray(knots["knot_log_freq"]),
            "ghost_mask": np.asarray(knots["ghost_mask"]).astype(int),
            "lorentz_flat": np.asarray(knots["lorentz_flat"]),
            "n_lorentz": int(knots["n_lorentz"]),
            "smoothing": {"window": 5, "poly": 2},
            "components": {
                c: {
                    "log10_value": np.asarray(knots["components"][c]["log10_value"]),
                    "sign": float(knots["components"][c]["sign"]),
                }
                for c in COMPONENTS
            },
        }
        result = PipelineResult(
            schema_version="1",
            model_name="unmodelled",
            segment_idx=0,
            method="mle",
            science_band=[1e-4, 1e-1],
            param_names=names,
            mle={n: float(v) for n, v in zip(names, x0)},
            extras=extras,
        )
        C_recon = covariance_from_result(result, science_freq)
        assert np.allclose(C_recon, model(science_freq, x0))
