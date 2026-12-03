import pytest
from lisa_noise.sampler.eryn import Eryn


def test_eryn_init():
    log_likelihood = lambda x: x
    priors = {}
    with pytest.raises(ValueError):
        sampler = Eryn(log_likelihood, priors)
    sampler = Eryn(log_likelihood, priors, ndim=1)
    assert sampler._nwalkers == Eryn.default_kwargs["nwalkers"]
    assert sampler._ndim == 1

    sampler = Eryn(log_likelihood, priors, ndim=10, nwalkers=10)
    assert sampler._nwalkers == 10
    assert sampler._ndim == 10
