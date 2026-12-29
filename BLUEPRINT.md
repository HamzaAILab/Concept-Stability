# Reconstructing concept stability estimation

**Method specification**  
M.-H. Ibrahim and R. Missaoui, [Approximating concept stability using variance reduction techniques](https://doi.org/10.1016/j.dam.2019.03.002), *Discrete Applied Mathematics* 273 (2020), 117–135. All section, equation, algorithm, table and figure references below refer to this article. The supplied 19-page paper ends with references and has no appendix.

**Primary decision.** Estimate extensional stability by sampling subsets of the intent. This follows Eqs. (4), (7) and Algorithms 1–5. Keep the dual measure available for validation. Reconstruct the experimental protocols and measure the results independently. The article supplies plots but no raw run logs, seeds or complete parameter settings.

## 1. Computing environment

| Component | Published in §4.1, p. 127 | Design target |
|---|---|---|
| FCA | Python extension of Sebastian Bank’s Concepts 0.7.11 | Python 3.11, integer bitsets and a closed-intent enumerator. Use the original package as an optional independent check where compatible. |
| Hardware | Intel Core i7-2600 at 3.20 GHz, 16 GB RAM, Windows 10 | Single CPU worker for timings. Record CPU, OS, memory, versions and thread count. No GPU required. |
| Supporting libraries | No other versions specified | NumPy 1.26.4 for matrices and PCG64 random streams, PyYAML 6.0.2 for configuration, Matplotlib 3.9.2 for figures, pytest 8.3.4 for tests. Standard library for CSV, hashing, logging, checkpoints and timing. |

See requirements.txt for the tested versions. Implement Algorithm 3 directly to preserve its direction numbers and additive shifts. There are no learned layers, loss function, optimizer, learning rate, training batches, epochs or model weights. The execution loop schedules simulation trials.

## 2. Data and validation

### Published targets

Table 2, p. 127, gives the following object-by-attribute binary contexts. Figure 1 is a separate worked example.

| Context | Shape | Reported maximum intent | Concepts | Source as cited in the article |
|---|---:|---:|---:|---|
| Mushroom | 8,416 × 128 | 22 | 238,710 | UCI Mushroom, ref. [4] |
| Phytotherapy | 142 × 108 | 11 | 304 | Diseases and medicinal plants, Alpen (2010), ref. [1] |
| PediaLanguages | 316 × 169 | 8 | 188 | Countries and official languages, ref. [31], [footnote 4](http://icfca2012.markuskirchberg.net/index.php?page=webDataSets) |
| WomenDavis | 18 × 14 | 8 | 67 | Women and attended events, ref. [11], [footnote 5](http://www.upriss.org.uk/fca/examples.html) |
| Digits | 10 × 7 | — | — | Fig. 1, p. 119, footnote 1 |

**Acquisition status.** The PDF supplies the Digits matrix. The four experimental matrices were not attached. Source pointers have not been verified as exact historical snapshots. Prefer original binary contexts, then documented conversions of available real data, then clearly labeled synthetic substitutes as authorized. Never pad or delete records simply to match Table 2.

### Proposed preparation

1. Read Burmeister CXT or labeled binary CSV. Validate dimensions, unique identifiers, Boolean entries and missing values. Preserve duplicate incidence patterns with distinct identifiers. Preserve source column order as the canonical attribute order and record any alternative sorting.
2. For raw Mushroom data, create one indicator per feature–value pair. Provisionally omit the class and encode unknowns explicitly. For the other contexts, pivot unique object–attribute incidences to ones, retaining the supplied object and attribute rosters. Record all transformations, provenance, file checksums and discrepancies.
3. Represent the matrix as Boolean `incidence` of shape $(|G|,|M|)$, with one object bitset per attribute and one attribute bitset per object. Enumerate each closed intent once by NextClosure or an equivalent canonical closure traversal. Derive its extent, validate both derivations, and retain stable concept IDs.
4. Audit the complete lattice and the nonempty-extent subset separately. The bottom concept has intent $M$ because $M''=M$. Thus **none of the four maximum intent sizes in Table 2 can describe an unfiltered complete lattice**. Compare both counts to Table 2. Use the complete lattice for the stated whole-set metric, with a separately labeled nonempty-extent analysis. Handle the bottom analytically or by the exact recurrence below. Never enumerate $2^{169}$ subsets.
5. No train, validation or test split. Experiments I and II evaluate the whole chosen concept population. III applies its own eligibility filter. Each run yields aligned exact and estimated vectors of length $|C|$, with one scalar time per concept and order. Generate ranks on demand, using arbitrary-width integers for large intents.
6. If data are missing, generate seeded binary contexts using a small set of repeated attribute patterns with controlled overlap. Match matrix dimensions for loader tests and bound the number of distinct patterns for fast enumeration. Record actual lattice statistics. Shape matching alone cannot recover the original incidence structure or accuracy curves.

## 3. Mathematical specification

### FCA and subset indexing (§§2.1–2.3)

Write $\mathcal K=(G,M,I)$ for `context`, with $I\subseteq G\times M$. For $c=(A,B)$, `extent` is $A$ and `intent` is $B$. The derivations are

$$
A'=\{m\in M\mid \forall g\in A,\ (g,m)\in I\},\qquad
B'=\{g\in G\mid \forall m\in B,\ (g,m)\in I\}.
$$

Map these to `derive_attributes` and `derive_objects`. An empty intersection returns the full opposite universe. Apply twice for `closure`. Require $A'=B$, $B'=A$, $A''=A$, $B''=B$. Let $\ell=|B|$ be `intent_size`, $n=2^\ell$ be `population_size`, and $\mathcal P(B)$ include both endpoints.

**Eqs. (1), (2), (6).** For $B=\{a,c,d,g\}$, the exact ordered lists below are regression fixtures. Concatenation denotes a subset.

| Equation | Order | Subsets at positions 1 through 16 |
|---|---|---|
| (1) | `lexicographic` | $a,ac,acd,acdg,acg,ad,adg,ag,c,cd,cdg,cg,d,dg,g,\varnothing$ |
| (2) | `binary_control` | $\varnothing,g,d,dg,c,cg,cd,cdg,a,ag,ad,adg,ac,acg,acd,acdg$ |
| (6) | $X=\{x_1,\ldots,x_n\}$ | $\mathcal P(B)=\{b_{x_1},\ldots,b_{x_n}\}$ in the selected order. In Eq. (1), $b_{x_1}=a$, $b_{x_2}=ac$, $b_{x_{16}}=\varnothing$. |

Map one-based `position` to zero-based `rank` once. Binary control reads the first attribute from the most significant bit. Lexicographic order visits each nonempty prefix before its descendants, then appends the empty set. Skip entire prefix subtrees using their sizes $2^r$ for $r$ remaining attributes. Avoid powerset materialization.

**Eqs. (3) and (4).** Preserve the paper’s subscripts.

$$
\sigma_{in}(c)=\frac{|\{e\in\mathcal P(A)\mid e'=B\}|}{2^{|A|}},
\qquad
\sigma_{ex}(c)=\frac{|\{e\in\mathcal P(B)\mid e'=A\}|}{2^{|B|}}.
$$

Use `sigma_in` for object subsets and `sigma_ex` for attribute subsets. The article relates the former to robustness at retention probability $\alpha=0.5$. Its §2.3 closing sentence calls the subsequent measure intentional, whereas §3.1 explicitly starts from Eq. (4).

**Exact reference, proposed optimization.** Exhaustively count generators on small intents. For larger contexts, group subsets by their unique closure. With $D$ ranging over closed proper subintents of $B$, compute in ascending cardinality

$$
h(B)=2^{|B|}-\sum_{D\subsetneq B,\ D''=D} h(D),\qquad
\sigma_{ex}(c)=h(B)/2^{|B|}.
$$

Here `generator_count` is $h$. Every subset of a closed $B$ closes inside $B$, proving the partition. Use integer arithmetic, indexed subset queries or a trie, and cache counts before applying population filters. Check $\sum_D h(D)=2^{|M|}$ over the complete lattice. Benchmark before a full Mushroom run. A dense all-pairs matrix is unnecessary.

### Sampling equations (§§2.4–3.2)

**(5)** For independent uniform MCS, precision `epsilon` and failure probability `delta`,

$$
N>\frac{1}{2\epsilon^2}\ln\frac{2}{\delta}.
$$

Use floor plus one for `minimum_samples`. The confidence statement is $\Pr(|\tilde\sigma-\sigma|\le\epsilon)\ge1-\delta$. At $\epsilon=\delta=0.1$ the minimum is 150. At $0.001$ for both it is 3,800,452, whereas p. 121 gives approximately $3.8\times10^4$. Retain the equation.

**(7)** For a uniformly chosen subset, `sigma_exact` is

$$
\sigma(c)=\frac{|\{b_{x_i}\in\mathcal P(B)\mid b_{x_i}''=B\}|}{2^{|B|}}
=\Pr(b_{x_i}''=B).
$$

**(8)** For `pmf` and `cdf` on the indexed support,

$$
P_X(x_i)=\begin{cases}1/n&x_i\in X\\0&\text{otherwise}\end{cases},
\qquad F_X(x_i)=\begin{cases}1&i=n\\i/n&1\le i<n\\0&\text{otherwise.}\end{cases}
$$

**(9)–(10)** Use `samples` $S$ as a sequence with multiplicities, `sample_size` $N=|S|$, `hit` $g$, and `sigma_hat` $\tilde\sigma$.

$$
\tilde\sigma(c)\equiv\tilde\sigma(c;N)=\frac1N\sum_{x_s\in S}g(x_s),
\qquad g(x_s)=\begin{cases}1&b_{x_s}''=B\\0&\text{otherwise.}\end{cases}
$$

The printed indicator uses $x_i$ inside the condition. Use the current draw $x_s$. For a formal concept, $b'=A$ is equivalent to $b''=B$, so a single extent intersection suffices.

**(11)–(14)** Let `strata` $K$ denote the number of equal-probability strata $u_j$, `jitter` $r_{ij}\in(0,1)$, `point` $s_{ij}$, and `distribution_params` $\Theta$.

$$
\bigcup_{j=1}^K u_j=X,\qquad \bigcap_{j=1}^K u_j=\varnothing. \tag{11}
$$

$$
s_{ij}=\frac{j-1}{K}+\frac{r_{ij}}K,\qquad
x_j=F_X^{-1}(s_{ij};\Theta). \tag{12–13}
$$

$$
S=\begin{bmatrix}
b_{x_{11}}&\cdots&b_{x_{1K}}\\
b_{x_{21}}&\cdots&b_{x_{2K}}\\
\vdots&\ddots&\vdots\\
b_{x_{N_s1}}&\cdots&b_{x_{N_sK}}
\end{bmatrix},\qquad N_s=N/K. \tag{14}
$$

Use $x_{ij}$ for the draw in Eq. (13). Enforce pairwise disjoint probability intervals $((j-1)/K,j/K]$. A discrete rank can span adjacent intervals when $K$ does not divide $n$. The rectangular matrix applies when $K$ divides $N$. Section 5 below specifies the other cases.

### Inverse transforms (Table 1, p. 123)

| Distribution | Printed $F_X^{-1}(s_i)$ | Parameter map |
|---|---|---|
| Uniform | $\lceil s_i n\rceil$ | $n$ → `population_size` |
| Geometric | $\lfloor\ln(1-s_i)/\ln(1-p)\rfloor$ | $p\in(0,1)$ → `geometric_p` |
| Log-Weibull | $\lceil\alpha-\beta\ln(-\ln s_i)\rceil$ | $\alpha,\beta\in(0,1)$ → `location`, `scale` |

Only uniform maps directly to the intended one-based support. For numerical safety keep logarithm inputs strictly inside $(0,1)$. Preserve the printed raw transforms and record support corrections separately.

### Algorithms 1–5 (pp. 120–125)

1. **MCS.** Initialize `count` to zero. Draw $N$ independent uniform subsets with replacement. For each subset $b$, increment if $b'=A$. Return $\mathrm{count}/N$. For the distribution comparison in §4.2, also run independent uniform points through the requested inverse transform. Retain direct uniform MCS as a control.
2. **LHS.** Initialize the count. Algorithm 2 sets $N_s=\lceil N/K\rceil$. For each stratum $j$ and local draw $i$, generate independent $r_{ij}$, apply Eqs. (12)–(13), decode the indexed subset and count successful closures. Return the mean using the budget policy in §5 below.
3. **GenerateSobol.** For $i=1,\ldots,N$, form Gray code $h_i=i\oplus\lfloor i/2\rfloor=\sum_{j=0}^{l}a_j2^j$ (`gray`, `bits`). The text defines $v_j=z_j/2^j$, $0<z_j<2^j$, beginning $.1_2,.11_2,.111_2$. Extend as $z_j=2^j-1$ (`directions`). The printed XOR $u_i=a_1v_1\oplus\cdots\oplus a_lv_l$ and conversion $q_i=\sum_{j=0}^{l}a_j2^{-j-1}$ reuse digit labels. Resolve by selecting $v_{j+1}$ for Gray bit $a_j$, XORing aligned binary fractions, then reading the resulting fractional bits as `sobol_point` $q_i$. Shift by $d_i\in(0,1)$ to obtain $s_i=(q_i+d_i)\bmod1$. Require $h_2=3$, $u_2=.01_2$, $q_2=0.25$, $d_2=0.9\Rightarrow s_2=0.15$ within rounding tolerance.
4. **SoS.** Start with zero hits. For each $i$, call Algorithm 3, invert the CDF, decode $b_{x_i}$, test $b_{x_i}''=B$ and accumulate. Return the hit fraction. Include sequence generation in timing.
5. **LSS.** Initialize the count. For each one-based stratum $i$, reset its sample list. For local draw $j$, use an independent uniform variate in odd strata and GenerateSobol$(j)$ in even strata. Scale into stratum $i$, invert, decode, test and accumulate, preserving duplicates. Return the hit fraction. Reset the Sobol index in each even stratum. See §5 for the index correction.

Optional selection after estimation retains concepts with $\tilde\sigma(c)\ge\gamma$, $\gamma\in[0,1]$. No numerical threshold was reported. Leave selection disabled in the experiments.

**Analytical context (§§3.3, 3.5).** The article discusses random discrepancy $O(\log N/\sqrt N)$, MCS error $O(N^{-1/2})$, Sobol $O((\log N)^q/N)$ with $q=1$, the LHS factor $(N-1)/N$, and an LSS expression $\sum_{i=1}^K[(N-1)/N][(\log N)^q/N]$, giving $O(K(N-1)\log N/N^2)$ for $q=1$. These are the authors’ comparisons. They do not determine any simulated error. In particular, the stated LSS dependence on $K$ and the verbal trend differ. Measure each setting independently.

## 4. Experiments and outputs

**Eq. (15)** maps `mean_absolute_error` to the unweighted mean over the eligible concepts $C$.

$$
\xi=\frac1{|C|}\sum_{c_k\in C}|\tilde\sigma(c_k)-\sigma(c_k)|.
$$

**Eq. (16)** maps `mean_elapsed_seconds` to seconds per concept averaged across both orders.

$$
\tau=\frac1{2|C|}\sum_{c_i\in C}(t_i^{BC}+t_i^{Lexico}).
$$

Here `time_binary` and `time_lexico` include point generation, mapping, decoding and closure tests. Record total wall time independently. Exclude loading, lattice construction, exact references, plotting, logging and checkpoint I/O from the estimator timer.

| Experiment | Published settings (§4.2, pp. 127–133) | Output |
|---|---|---|
| I · Q1–Q3 | All four datasets, four estimators, two orders, three transforms, every integer $N=1,\ldots,100$. LHS/LSS use $K=4$ when $n>8$, otherwise $K=2$. | Figs. 2–5, one per dataset. Each has three rows for uniform, geometric and log-Weibull, with lexicographic on the left and binary control on the right. Plot $\xi$ against $N$ for each method. |
| II · Q4 | Same factors as I. Continue to average absolute error 0.01. Count Sobol generation time per footnote 7. | Fig. 6, four dataset panels. Group bars by distribution, in order SoS, MCS, LHS, LSS. Report $\tau$, achieved errors and stopping budgets. |
| III · Q5 | LHS and LSS only, both orders, uniform, $2^{|B|}\ge10$ (equivalently $|B|\ge4$), $N=150$, $K=2,\ldots,10$. | Fig. 7, four dataset panels with $\xi$ against $K$. Retain both orders and display their arithmetic mean as a proposed aggregation. |

Recreate Table 1 as transform documentation, Table 2 as a published-versus-observed audit, and Fig. 1 as a labeled matrix and concept cover graph. Use blue dashed LHS, black dotted MCS, green dash-dot LSS and red solid SoS in Figs. 2–5. In Fig. 7 use blue dashed LHS and red solid LSS. Save numeric results before rendering. A full Experiment I has 9,600 aggregate rows per replicate and Experiment III has 144 before averaging orders.

**Comparison criteria.** Section 4 reports lowest error and time for SoS, best overall performance under uniform sampling, no universal winner between orders, and elbows around $K=4$ for LHS and $3$–$6$ for LSS. Compare measured ranks and marginal changes against these observations. Do not force curves, infer exact numbers from chart pixels or tune parameters to reproduce the rankings.

## 5. Ambiguities and proposed decisions

All choices in this section are reconstruction assumptions or consequences of the printed mathematics.

| Issue | Proposed handling and consequence |
|---|---|
| Historical inputs and concept filters | Record complete and nonempty-extent counts and maxima. Preserve both analyses if the published population remains uncertain. Record column ordering because it changes rank-to-subset mapping. |
| Missing $p,\alpha,\beta$ | Use 0.5 for each only as a labeled exploratory default. Keep all three configurable. Report a sensitivity grid using 0.25, 0.5 and 0.75 on small contexts. No published value can be inferred from Table 1. |
| Finite support | Treat geometric output as zero-based and add one. Treat log-Weibull as one-based. For exploratory runs, saturate out-of-range positions to $[1,n]$ and report the fraction corrected at each end. Provide a strict mode that flags invalid ranks. Map a uniform zero endpoint to position 1. |
| Nonuniform sampling | Eq. (9) under rank masses $w_i$ targets $\sum_i w_i g(x_i)$, generally different from $n^{-1}\sum_i g(x_i)$. Keep the published unweighted mean and compare with uniform exact stability. On small contexts compute the resulting bias directly. A nonuniform run may never reach 0.01. |
| Sobol randomization | Preserve independent $d_i$ as the literal Algorithm 3 profile. Also test a shared random shift per sequence, separately labeled. Independent uniform shifts modulo 1 make the points independent uniforms conditional on the deterministic sequence. The shared shift preserves relative spacing. This distinction affects SoS and LSS. |
| Uneven budgets | Algorithms 2 and 5 may take $K\lceil N/K\rceil>N$ draws yet divide by $N$. Use exactly $N$ draws, allocating $\lfloor N/K\rfloor$ per stratum and one extra to a uniformly chosen set of $N\bmod K$ distinct strata. This handles $N<K$. Log both requested and realized draws. Also compare ceiling allocation normalized by actual draws. For $n=1$ the sole subset repeats. |
| LSS indexing | Lines 8 and 14 print $(j-1+r_j)/K$ although $i$ indexes strata. Use $(i-1+r_j)/K$ so draws stay in their strata. Lines 19–21 must consistently refer to the current draw. At $K=1$ the odd-stratum rule gives MCS. |
| Experiment II stopping | For each order separately, evaluate cumulative estimates at increasing integer $N$ and stop at the first whole-population $\xi\le0.01$. Use randomized complete cycles of strata for incremental draws. Record the first crossing and cumulative estimator time, then combine orders by Eq. (16). Proposed cap of 100,000 draws per concept, configurable. Report unreached cases as censored, leave paired $\tau$ missing if either order fails, and never substitute the cap as a successful time. |
| Seeds and repetitions | The paper specifies neither. Proposed base seed 42, one primary run and optional 10 independent replications. Derive streams from stable dataset, concept, experiment, method, distribution, order, budget and replicate IDs. Omit varying budget from incremental streams in II. Report per-run metrics before summarizing replicates. |
| Runtime and precision | Use a monotonic high-resolution timer and record machine details. Avoid float-only rank generation for very large $n$. Use sufficient random bits and precision for inverse mapping, or explicitly flag unsupported precision. Keep exact reference caches separate from timed sampling. |

## 6. Verification and implementation

**Hand check from Fig. 1.** In object order 0 through 9 the row intents are $acdefg,fg,abcef,abcfg,bdfg,abcdg,bcdeg,afg,abcdefg,abdfg$. For $A=\{0,5,8\}$ and $B=\{a,c,d,g\}$, only $acd$ and $acdg$ derive $A$. Hence Eq. (4) gives $2/16=0.125$. Both $\{0,5\}$ and $\{0,5,8\}$ derive $B$, so Eq. (3) gives $2/8=0.25$. The latter differs from the value printed in §2.3. Use the matrix and definitions as the test oracle.

**Planned tests**

- Check closure laws, empty-set derivations, the Digits example, order fixtures and exact counts against brute force on small random contexts.
- Require each order to visit every subset exactly once. Verify the Sobol worked example, boundary ranks, repeated draws, $N<K$, nondivisible budgets and estimates in $[0,1]$.
- For uniform LHS with $K=N=n$, require exact stability. For $K=1$, check equivalence to MCS with matched random numbers. Exercise both shift profiles and all three transforms.
- Validate Eqs. (15) and (16) on hand-calculated vectors. Test successful and censored stopping, deterministic resume, filtered populations and empty-filter reporting.
- Smoke-test all four input shapes with bounded synthetic contexts and run reduced experiments end to end. Check generated data tables and figure panels. Keep synthetic and real outputs in separate directories.

| Planned file | Responsibility |
|---|---|
| `requirements.txt`, `config.yaml` | Tested versions, input manifests, experimental grids, seed, shift mode, budget rules and limits |
| `src/dataset.py` | Loaders, provenance, Digits, synthetic generation and context validation |
| `src/model.py` | FCA operations, exact counts, ranking, inverse transforms and Algorithms 1–5 with equation references |
| `src/train.py` | Experiment scheduling, structured logs and restartable checkpoints with configuration and input hashes |
| `src/evaluate.py` | Metrics, timing summaries, tables, figures and discrepancy report |
| `test_pipeline.py`, `README.md` | Smoke tests, installation, Windows execution instructions and full experiment commands |

