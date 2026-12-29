## Experiments

~~~sh
python -m src.train --out my_pilot
python -m src.evaluate my_pilot
python -m src.train --config grid.yaml --out my_grid
python -m src.evaluate my_grid
python -m src.train --config filtered.yaml --out my_filtered
python -m src.evaluate my_filtered
~~~

| Run profile | Settings | Population | Experiment II cap |
|---|---|---|---|
| results | config.yaml, eight budgets | complete | 500 |
| grid | grid.yaml, N from 1 through 100 | complete | 500 |
| filtered | filtered.yaml, N of 1, 10, 50 and 100 | nonempty extent | 100 |

To run the longer protocol on the configured inputs, use the following commands. The full flag sets 100 budgets and raises the cap to 100,000. It can take many hours, especially when a biased distribution misses the target. Change datasets in a copy of config.yaml to use historical inputs if available. A full grid on 238,710 concepts requires almost 29 billion Experiment I draws alone.

~~~sh
python -m src.train --config config.yaml --full --out long_run
python -m src.evaluate long_run
~~~

Run from the repository root. Repeat a training command with the same output directory to resume completed cells from checkpoint.jsonl. An interrupted cell restarts. Use a fresh folder for changes to inputs, simulation code or settings. A run uses one worker. The scripts simulate estimators without fitting learned parameters. Use the four dataset names and default factor order to preserve the paper's figure layout. Replicate numbers start at zero. Set replicates to 10 for ten streams and separate figure directories.

## Reading the output

- src/dataset.py validates the context. src/model.py enumerates closed intents and counts exact generators by closure partition. The dual is available as sigma_in. src/train.py schedules trials and src/evaluate.py builds figures and summaries.
- table2.csv compares complete and nonempty populations. The context digest covers labels and ordered bitsets. In exact.csv, bit zero in intent_hex corresponds to the first column in attributes.json. Counts are computed before filtering.
- Experiment I reports mean absolute error per order and budget. Experiment II checks every cumulative draw count, stopping independently for each order at error ≤ 0.01. Its requested column is the cap. The actual column gives mean draws per concept. Times in seconds include sampling, decoding and hit testing, excluding RNG initialization, loading, exact references and error checks. A blank paired time indicates censoring. Experiment III uses uniform draws, intent size ≥ 4, N = 150 and K from 2 to 10.
- Fig1.png and figures_0/Fig2.png through Fig7.png show the Digits lattice and measured results. Figures 6–7 combine explicitly labeled sources. errors.csv averages over budgets, timings.csv combines successful pairs and strata.csv reports successive changes. Per-order observations remain in real and synthetic subfolders.
- digits_bias.csv integrates the clipped rank masses analytically. digits_profiles.csv compares shifts and allocations at 31 draws. The literal independent shift randomizes each Sobol point separately. Set shift to shared to use one shift per sequence. Set allocation to ceiling for whole cycles in I and III. All estimates divide by realized draws. II always uses balanced prefixes.
- The sampler uses one independent PCG64 stream per condition and concept. Uniform positions use integer arithmetic even at 169 attributes. Nonuniform transforms use floating-point logarithms, with endpoints bounded to the open unit interval. Turn strict on to raise an exception for out-of-support positions. Nonuniform sample means can converge to a different target.

## Table 1. Transform conventions

| Transform | Printed expression | Implementation |
|---|---|---|
| Uniform | ceil(s n) | One-based, with zero mapped to 1 |
| Geometric | floor(log(1−s) / log(1−p)) | Add 1, then clip |
| Log-Weibull | ceil(α − β log(−log s)) | Clip to [1,n] |

The exploratory values of p, α and β are 0.5. Copy config.yaml to change these values. In the output, low and high are fractions of corrected draws. For all mathematical choices and paper discrepancies see [the method specification](../BLUEPRINT.md).
