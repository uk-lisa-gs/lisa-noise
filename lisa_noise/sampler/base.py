# Licensed under an apache style license -- see LICENSE.md


class Sampler(object):
    """
    """
    init_args = []
    def __init__(self, log_likelihood, priors, **kwargs):
        self.log_likelihood = log_likelihood
        self.priors = priors
        self.kwargs = kwargs
        self._init_args()
        self._initialise_sampler()

    def _initialise_sampler(self):
        self.sampler = None

    def _init_args(self):
        for param in self.init_args:
            fallback = self.default_kwargs.get(param, None)
            val = self.kwargs.pop(param, fallback)
            if val is None:
                raise ValueError(
                    f"{param} needed to initialise the sampler and there is "
                    f"no stored default. Please provide a value for {param}"
                )
            setattr(self, f"_{param}", val)

    @property
    def sampler_init_kwargs(self):
        return {
            key: value
            for key, value in self.kwargs.items() if key not in self.init_args
        }

    @property
    def sampler_init_args(self):
        return self.log_likelihood, self.priors
