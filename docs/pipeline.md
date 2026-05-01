# Running the pipeline

## Submit to HTCondor

```bash
lisa-noise-pipe submit --config path/to/config/conf.yaml --scheduler condor
```

then submit with

```bash
condor_submit_dag pipeline.dag
```

## Run a single segment directly

```bash
lisa-noise-pipe run --config path/to/config/conf.yaml --segment 0
```

## Verify results for a segment

After the pipeline has run, sanity-check the MLE output for a given segment by comparing the reconstructed noise covariance against the L1 noise estimates and the data periodogram:

```bash
lisa-noise-verify \
    --result /data/altair/lisa/mojito_data/results_from_pipeline/segment_0.h5 \
    --data   /data/altair/lisa/mojito_data/processed_segments/processed_noise_segments_full.h5 \
    --output segment_0_verify.png
```