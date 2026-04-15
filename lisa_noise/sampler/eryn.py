# Licensed under an apache style license -- see LICENSE.md

from .base import Sampler


class Eryn(Sampler):
    """
    """
    def _initialise_sampler(self):
        from eryn.ensemble import EnsembleSampler
        self.sampler = EnsembleSampler(
            *self.sampler_init_args,
            **self.sampler_init_kwargs,
        )
