# Usage

## Modelled approach

The modelled approach parameterises the two fundamental LISA instrument noise
sources — **OMS** (Optical Metrology System) and **TMI** (Test Mass
Interferometer) — as splines, then propagates them through SEGWO to predict
the XYZ PSD and CSD matrix used in the Whittle likelihood.

### Basic example

```{literalinclude} ../examples/modelled.py
:language: python
```

### Using JAX and JIT

The likelihood is array-agnostic via the `xp` argument. Pass `jax.numpy` to
run on GPU/TPU or to JIT-compile the inner loop for faster CPU sampling.

```python
import jax
import jax.numpy as jnp
from functools import partial
from lisa_noise.likelihood import log_likelihood

# Wrap with jnp and mark non-array arguments as static so JAX can trace through.
jit_log_likelihood = jax.jit(
    partial(log_likelihood, xp=jnp),
    static_argnames=("model", "N", "delta_t"),
)

# Convert data arrays to JAX arrays once, before the sampling loop.
freq_jax = jnp.array(freq)
data_jax = jnp.array(data_fft_arr)   # shape (N_f, 3)
mask_jax = jnp.array(likelihood_mask) # boolean, shape (N_f,)

# First call traces and compiles; subsequent calls use the cached XLA kernel.
ll = jit_log_likelihood(
    freq_jax,
    data_jax,
    parameters,
    model=my_model,   # must be a JAX-compatible callable
    N=noise_data.N,
    delta_t=noise_data.dt,
    mask=mask_jax,
)
```

`model`, `N`, and `delta_t` are recompiled if their values change, so keep
them constant within a sampling run. `parameters` is a JAX pytree (dict of
arrays) and is fully traced.

