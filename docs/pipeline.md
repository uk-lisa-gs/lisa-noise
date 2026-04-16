# Pipeline

`lisa-noise` estimates LISA instrument noise properties from TDI XYZ channel data using Bayesian Inference.

![Pipeline diagram](pipeline.svg)

---

## Stages

**Input data** — TDI time-series or time frequency series in the XYZ channels.

**Data processing** — mojito-processor to load and process the data.

**Model choice** — selected via config. Two paths are supported:

- **Modelled** — parameterises the OMS (Optical Metrology System) and TMI (Test Mass Interferometer) noise sources as splines, then propagates them through SEGWO (the LISA response package) to predict the observable XYZ PSD and CSD. 
- **Unmodelled** — fits splines directly in XYZ space with inverted Lorentzians to capture the TDI turning points. Priors and knot positions are defined in config.


**Likelihood** — Masked Whittle log-likelihood evaluated over the unmasked frequency bins.

**Sampler** — eryn MCMC, with a sampler-agnostic interface planned. 

**Outputs** — posterior samples and XYZ PSDs/CSDs saved to HDF5.
