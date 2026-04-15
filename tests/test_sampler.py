from lisa_noise.sampler.eryn import Eryn


def test_eryn_init():
    log_likelihood = lambda x: 10
    priors = {}
    sampler = Eryn(test, priors)
    with pytest.raises(ValueError):
        sampler = Eryn(test, priors)
    sampler = Eryn(test, priors, ndim=1)
    assert sampler.nwalkers == Eryn.default_kwargs["nwalkers"]
    assert sampler.ndim == 1

    sampler = Eryn(test, priors, ndim=10, nwalkers=10)
    assert sampler.nwalkers == 10
    assert sampler.ndim == 10
