# Licensed under an apache style license -- see LICENSE.md

from .base import Sampler


class Eryn(Sampler):
    """
    """
    default_kwargs = {
        "nwalkers": 800,
    }
    init_args = ["nwalkers", "ndim"]
    def _initialise_sampler(self):
        from eryn.ensemble import EnsembleSampler
        self.sampler = EnsembleSampler(
            *self.sampler_init_args,
            **self.sampler_init_kwargs,
        )

    @property
    def sampler_init_args(self):
        orig = super().sampler_init_args()
        return (self._nwalkers, self._ndim) + orig
