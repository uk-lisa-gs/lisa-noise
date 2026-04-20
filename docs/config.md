# Configuration reference

`lisa-noise` is configured via YAML files loaded with [OmegaConf](https://omegaconf.readthedocs.io/).
You can supply zero, one, or several config files on the command line — later files override earlier ones,
and anything not specified falls back to the built-in defaults.

```bash
lisa-noise-pipe processed.h5                          # all defaults
lisa-noise-pipe processed.h5 my_config.yaml           # partial override
lisa-noise-pipe processed.h5 base.yaml experiment.yaml  # layered overrides
```

---

## `prior`

Controls the width of the uniform prior placed on each spline knot.

| Key | Default | Description |
|-----|---------|-------------|
| `width_dex` | `4.0` | Full width of the prior on each knot in log₁₀ units. Each knot can move ±`width_dex/2` decades from its seed value. |

**Example**

```yaml
prior:
  width_dex: 2.0  # tighter prior — knots constrained to ±1 decade
```

---

## `sampler`

Settings for the [eryn](https://eryn.readthedocs.io/) ensemble MCMC sampler.

| Key | Default | Description |
|-----|---------|-------------|
| `n_walkers` | `40` | Number of ensemble walkers. Must be at least twice the number of parameters. |
| `n_temps` | `3` | Number of parallel-tempering levels. Higher values improve exploration of multimodal posteriors at the cost of runtime. |
| `n_steps` | `6000` | Total MCMC steps per run. No burn-in is applied automatically — thin or discard post-hoc. |
| `seed` | `42` | Global random seed for reproducibility. |

**Example**

```yaml
sampler:
  n_walkers: 80
  n_temps: 5
  n_steps: 10000
  seed: 123
```

---

## `output`

Controls where results are written.

| Key | Default | Description |
|-----|---------|-------------|
| `file` | `"segment{segment}_samples.h5"` | Path for the eryn HDF5 backend. `{segment}` is replaced with the `--segment` index at runtime. |
| `overwrite` | `false` | If `true`, delete any existing backend and restart sampling from scratch. Equivalent to passing `--overwrite` on the command line. |

The output HDF5 also contains per-segment summary quantities written after sampling:
covariance matrices at the posterior median, the frequency array, and the observation
start time `t0` for each segment.

**Example**

```yaml
output:
  file: "results/segment{segment}.h5"
  overwrite: true
```

---

## `science_band`

Defines the frequency band passed to the Whittle likelihood.

| Key | Default | Unit | Description |
|-----|---------|------|-------------|
| `f_min` | `1.0e-4` | Hz | Lower edge of the science band. |
| `f_max` | `1.0e-1` | Hz | Upper edge of the science band. |

**Example**

```yaml
science_band:
  f_min: 3.0e-4
  f_max: 5.0e-2
```

---

## `instrument`

Parametric seed values for the TMA and OMS noise shapes. These are **not sampled** —
they only set the starting point for the MCMC walkers by seeding the initial knot positions.

| Key | Default | Unit | Description |
|-----|---------|------|-------------|
| `testmass_asds` | `3.0e-15` | m/s²/√Hz | Test Mass Accelerometer (TMA) amplitude spectral density. |
| `testmass_fknees` | `4.0e-4` | Hz | TMA low-frequency knee. |
| `testmass_fbreak` | `8.0e-3` | Hz | TMA high-frequency break. |
| `oms_sci_carrier_asds` | `15.0e-12` | m/√Hz | OMS amplitude spectral density. |
| `oms_fknees` | `2.0e-3` | Hz | OMS low-frequency knee. |

**Example**

```yaml
instrument:
  testmass_asds: 4.0e-15
  oms_sci_carrier_asds: 20.0e-12
```

---

## `knots`

Controls the number and placement of spline knots.

| Key | Default | Description |
|-----|---------|-------------|
| `n_oms_knots` | `8` | Number of OMS knots placed log-uniformly inside the science band. |

TMA knots are placed adaptively around the spectral turning point; their count is
determined automatically from the science band and `instrument.testmass_fbreak`.

**Example**

```yaml
knots:
  n_oms_knots: 12
```

---

## `mask`

Controls which frequency bins are excluded from the Whittle likelihood.
Bins near TDI-2 PSD/CSD nulls are masked to avoid near-singular covariance matrices.

| Key | Default | Description |
|-----|---------|-------------|
| `n_buffer` | `100` | Number of bins masked either side of each detected null centre. |
| `min_null_depth` | `100.0` | Auto-detection threshold for PSD nulls (peak-to-null ratio). |
| `min_null_depth_cross` | `10.0` | Auto-detection threshold for CSD nulls. |
| `cluster_tolerance` | `10` | Detections within this many bins are merged into a single null. |
| `search_window` | `20` | Bins searched around each cluster centre when refining null location. |

**Example**

```yaml
mask:
  n_buffer: 50
  min_null_depth: 200.0
```
