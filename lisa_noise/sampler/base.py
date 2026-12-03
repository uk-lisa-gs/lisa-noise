# Licensed under an apache style license -- see LICENSE.md


class Sampler(object):
    """
    """
    init_args = []
    def __init__(self, log_likelihood, priors, **kwargs):
        self.log_likelihood = log_likelihood
        self.priors = priors
        self.kwargs = kwargs
        self._init_params()
        self._init_args()
        self._initialise_sampler()

    def _initialise_sampler(self):
        self.sampler = None

    def _init_params(self):
        self.default_kwargs.update(self.kwargs)
        for param, val in self.default_kwargs.items():
             setattr(self, f"_{param}", val)

    def _init_args(self):
        for param in self.init_args:
            if getattr(self, f"_{param}", None) is None:
                raise ValueError(
                    f"{param} needed to initialise the sampler and there is "
                    f"no stored default. Please provide a value for {param}"
                )

    @property
    def sampler_init_kwargs(self):
        return {
            key: value
            for key, value in self.kwargs.items() if key not in self.init_args
        }

    @property
    def sampler_init_args(self):
        return self.log_likelihood, self.priors

    def run_sampler(self):
        pass
