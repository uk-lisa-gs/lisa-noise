# Licensed under an apache style license -- see LICENSE.md


class Sampler(object):
    """
    """
    def __init__(self, log_likelihood, priors, **kwargs):
        self.log_likelihood = log_likelihood
        self.priors = priors
        self.kwargs = kwargs

    def _initialise_sampler(self):
        self.sampler = None
