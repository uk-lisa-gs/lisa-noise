# Installation

All installation is done with [uv](https://docs.astral.sh/uv/).

If you don't have `uv` yet, install it with:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Standard install

From the repository root:

```bash
uv pip install .
```

This installs `lisa-noise` and all required runtime dependencies (numpy, scipy, eryn, h5py, mojito, mojito-processor, matplotlib).

---

## Development install

Installs the package in editable mode with dev tooling (pre-commit, pytest, ruff):

```bash
uv pip install -e ".[dev]"
pre-commit install
```

The editable install (`-e`) means changes to source files take effect immediately without reinstalling.

---

## Optional extras

### bilby / pycbc likelihood wrappers

If you want to use the `bilby` or `pycbc` inference framework wrappers:

```bash
uv pip install -e ".[extras]"
```

### JAX backend

The Whittle likelihood (`lisa_noise.likelihood`) accepts an `xp` parameter that defaults to `numpy`.

**JAX:**

```bash
uv pip install -e ".[jax]"
```

**Using JAX in the likelihood:**

```python
import jax.numpy as jnp
from lisa_noise.likelihood import log_likelihood

log_likelihood(
    frequency_array=freqs,
    data=data,
    parameters=params,
    model=model,
    N=N,
    delta_t=delta_t,
    mask=mask,
    xp=jnp,   # swap numpy for jax.numpy here
)
```

---

## Installing multiple extras together

Extras can be combined with commas:

```bash
uv pip install -e ".[dev,jax,extras]"
```

---

## Running tests

```bash
uv run --extra test pytest
```

