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

If the user wants more information about the progress of the pipeline, they can add the `--verbose` flag to either of the above commands.

## Verify results for a segment

After the pipeline has run, sanity-check the MLE output for a given segment by comparing the reconstructed noise covariance against the L1 noise estimates and the data periodogram:

```bash
lisa-noise-verify  --result path/to/results/ --data processed_segments.h5 --segment 1 --save_result True --output path/to/directory/plot.png
```