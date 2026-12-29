# Concept stability dashboard

Run `python dashboard.py` from the project root and open [the local dashboard](http://127.0.0.1:8765/). The Python server computes the values. Opening dashboard.html directly skips the server.

## Compare estimators

1. Choose **Digits** to explore the 48 concepts in Figure 1, or **WomenDavis** for the 65 concepts in the NetworkX context. The remaining contexts use synthetic incidence patterns described in [data/README.md](data/README.md).
2. Keep **uniform** sampling and 100 draws for an initial comparison. Click **Run**.
3. Increase the budget to 500 and compare the numerical errors. Bar lengths are scaled separately for each run.
4. Switch from independent to shared shifts to see how preserving the relative spacing of Sobol points affects SoS and LSS.

| Control | Meaning |
|---|---|
| Subset order | Maps a sampled position to an attribute subset using lexicographic or binary control order. |
| Distribution | Uniform, geometric or log-Weibull. The latter two use parameters of 0.5 and can favor particular subsets. |
| Draws | 1–1,000 draws per concept. |
| Strata | Enter 0 for automatic selection, 2 strata for up to 8 subsets and 4 otherwise. Values 1–32 override this rule for LHS and LSS. |
| Sampling seed | Controls the random streams. The default is 42. |

Lower mean absolute error indicates closer agreement with exact stability. The table reports milliseconds per concept and the percentages of positions clipped at the lower and upper limits. A high clipping rate means many draws point to the same endpoint.

For batch experiments, see [the experiment guide](docs/Experiments.md).
