# Concept Stability — Variance Reduction Techniques

**Hamza AI Lab** · Mohamed Hamza Ibrahim

## Overview & Abstract

[Approximating concept stability using variance reduction techniques](https://doi.org/10.1016/j.dam.2019.03.002), published in *Discrete Applied Mathematics*, 273, 117–135 (2020), investigates how sampling can reduce the cost of estimating stability in Formal Concept Analysis (FCA).

**Abstract**

How often can we remove attributes from a formal concept and still identify exactly the same objects? Extensional stability measures the fraction of attribute subsets that preserve the concept’s extent. An intent with 30 attributes has more than a billion subsets, making direct enumeration expensive even for a single concept.

The study compares Monte Carlo sampling (MCS) with Latin hypercube sampling (LHS), scrambled Sobol sampling (SoS) and Latin supercube sampling (LSS). LHS divides the sampling space into strata. SoS uses a low-discrepancy sequence, and LSS combines stratification with Sobol sampling. The experiments examine how subset order, sampling distribution and the number of strata affect accuracy and computation time.

## Experimental Results & Key Figures

Section 4.2 of the [published article](https://doi.org/10.1016/j.dam.2019.03.002) compares the four methods on Mushroom, Phytotherapy, Pedia-Languages and WomenDavis. Figures 2–5 show mean absolute error as the sample size increases. The rows show uniform, geometric and log-Weibull distributions, and the columns compare lexicographic and binary control orders.

Figures 2–7 below are from pages 128–133 of the article. Click a figure to view it at full resolution.

<table>
<thead>
<tr><th width="55%">Published figure</th><th width="45%">Experiment and main published finding</th></tr>
</thead>
<tbody>
<tr>
<td width="55%" align="center"><strong>Figure 2</strong><br><a href="docs/published-figure-2.jpg"><img src="docs/published-figure-2.jpg" alt="Figure 2 — Mushroom · Sampling accuracy" width="450"></a></td>
<td width="45%" valign="top"><strong>Mushroom · Sampling accuracy</strong><br><br>Scrambled Sobol sampling converged quickly under uniform sampling in both subset orders. LSS followed closely under lexicographic ordering.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 3</strong><br><a href="docs/published-figure-3.jpg"><img src="docs/published-figure-3.jpg" alt="Figure 3 — Phytotherapy · Subset order" width="450"></a></td>
<td width="45%" valign="top"><strong>Phytotherapy · Subset order</strong><br><br>Phytotherapy was the exception to the general pattern of slightly lower errors with lexicographic ordering under the log-Weibull distribution.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 4</strong><br><a href="docs/published-figure-4.jpg"><img src="docs/published-figure-4.jpg" alt="Figure 4 — Pedia-Languages · Stratified sampling" width="450"></a></td>
<td width="45%" valign="top"><strong>Pedia-Languages · Stratified sampling</strong><br><br>LSS achieved slightly lower error than LHS under uniform sampling with lexicographic ordering and under geometric and log-Weibull sampling with binary control ordering.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 5</strong><br><a href="docs/published-figure-5.jpg"><img src="docs/published-figure-5.jpg" alt="Figure 5 — WomenDavis · Sampling distribution" width="450"></a></td>
<td width="45%" valign="top"><strong>WomenDavis · Sampling distribution</strong><br><br>The methods achieved their lowest errors under uniform sampling. The two subset orders produced similar results under this distribution.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 6</strong><br><a href="docs/published-figure-6.jpg"><img src="docs/published-figure-6.jpg" alt="Figure 6 — Time to reach a mean absolute error of 0.01" width="450"></a></td>
<td width="45%" valign="top"><strong>Time to reach a mean absolute error of 0.01</strong><br><br>SoS reached the target fastest. The article reports at least a fourfold speedup over MCS on Mushroom and Phytotherapy and roughly two orders of magnitude on Pedia-Languages and WomenDavis.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 7</strong><br><a href="docs/published-figure-7.jpg"><img src="docs/published-figure-7.jpg" alt="Figure 7 — Effect of the number of strata" width="450"></a></td>
<td width="45%" valign="top"><strong>Effect of the number of strata</strong><br><br>At 150 draws per eligible concept, the gains in accuracy began to level off near four strata for LHS and between three and six strata for LSS.</td>
</tr>
</tbody>
</table>

## Running the Dashboard

The interactive dashboard compares the four estimators against exact extensional stability. Install [Python 3.12](https://www.python.org/downloads/) and clone the repository.

```bash
git clone https://github.com/HamzaAILab/Concept-Stability.git
cd Concept-Stability
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
```

The dashboard opens with the NetworkX WomenDavis context and 100 draws per concept. Choose a context, subset order and distribution, then select **Run**. The dashboard calculates errors and timings locally. It includes the Digits example from Figure 1 and synthetic examples for Mushroom, Phytotherapy and Pedia-Languages.

Keep the terminal open while using the dashboard. Press **Ctrl+C** to stop the server. See [DASHBOARD.md](DASHBOARD.md) for controls and [the Windows and VS Code guide](docs/Windows-VSCode.md) for setup.

## How to Cite

Ibrahim, M.-H., & Missaoui, R. (2020). Approximating concept stability using variance reduction techniques. *Discrete Applied Mathematics, 273*, 117–135. https://doi.org/10.1016/j.dam.2019.03.002

```bibtex
@article{ibrahim2020stability,
  author  = {Ibrahim, Mohamed-Hamza and Missaoui, Rokia},
  title   = {Approximating concept stability using variance reduction techniques},
  journal = {Discrete Applied Mathematics},
  year    = {2020},
  volume  = {273},
  pages   = {117--135},
  doi     = {10.1016/j.dam.2019.03.002},
  url     = {https://doi.org/10.1016/j.dam.2019.03.002}
}
```
