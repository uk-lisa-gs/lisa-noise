# Pipeline

`lisa-noise` estimates LISA instrument noise properties from TDI XYZ channel data using Bayesian Inference.

![Pipeline diagram](pipeline.svg)

---

## Stages

**Input data** — Mojito L1 TDI time-series (with metadata relating to orbits). 

**Data processing** — mojito-processor to load and process the data.

**Data processing** — mojito-processor to load and process the data. *Note that lisa-noise is designed to be modular, so it can read in processed or unprocessed data and continue with the pipeline.*

**Model choice** — selected via config. Two paths are supported:

- **Modelled** — parameterises the OMS (Optical Metrology System) and TMI (Test Mass Interferometer) noise sources as splines, then propagates them through SEGWO (the LISA sensitivity curve/response package) to predict the observable XYZ PSD and CSD for first/second generation TDI variables. 
- **Unmodelled** — fits splines directly in XYZ space with inverted Lorentzians to capture the TDI turning points. Priors and knot positions are defined in config.

**Likelihood** — Masked Whittle log-likelihood evaluated over the unmasked frequency bins.

**Sampler** — eryn MCMC, with a sampler-agnostic interface planned. 

**Outputs** — median posterior estimates of the model parameters including useful metadata (time of epoch, LTTs used for analysis). 

**Post-Processing** -- Functions to input posterior samples and produce noise covariance matrices as a function of time of epoch and frequency. 
