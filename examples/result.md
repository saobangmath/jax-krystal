# PosteriorDB ST + Neural Transport — Results

Experiment notebook: `[posteriordb_st.ipynb](posteriordb_st.ipynb)`  
Method: CRAFT-style Simulated Tempering with learned NICE bridges (`krystal.tempering.Pipeline`)  
Targets: JAX unconstrained log-densities in `krystal.targets.posteriordb`  
Reference: posteriordb gold-standard draws (Stan HMC)

## Setup


| Knob                     | Value (smoke run)                                           |
| ------------------------ | ----------------------------------------------------------- |
| Levels                   | 6                                                           |
| Particles                | 128                                                         |
| Outer iterations         | 10                                                          |
| Inner sweeps (train)     | 40                                                          |
| Local RW-MH steps        | 3                                                           |
| Collect replicas × inner | 20 × 400                                                    |
| Flow                     | NICE, 4 layers, hidden `(64, 64)`                           |
| Easy distribution        | \pi_0 = \mathcal N(0, I)                                    |
| Bridge                   | geometric on log-density: (1-\beta)\log\pi_0 + \beta\log\pi |


Evaluation: constrained posterior means vs posteriordb reference means; 1D/2D overlays of reference draws vs ST target-level samples.

## Summary


| Posterior                                 | dim | `at_target` | mean |err| | Ladder status         |
| ----------------------------------------- | --- | ----------- | ---------- | --------------------- |
| `eight_schools-eight_schools_centered`    | 10  | 699         | **0.152**  | mixes; last edge weak |
| `eight_schools-eight_schools_noncentered` | 10  | 429         | **0.132**  | mixes well            |
| `low_dim_gauss_mix-low_dim_gauss_mix`     | 5   | 0           | —          | **stuck at level 0**  |
| `sblrc-blr`                               | 6   | 0           | —          | **stuck at level 0**  |


**Takeaway:** ST + neural transport recovers eight-schools posterior means close to Stan references under a short budget. The same recipe fails to put any mass on the target for the Gaussian mixture and Bayesian linear regression — the tempered ladder never leaves \pi_0.

## Eight schools (success)



### Centered

```
at_target=699
occupancy ≈ [0.135, 0.142, 0.133, 0.147, 0.150, 0.294]
edge accept ≈ [0.415, 0.337, 0.477, 0.273, 0.158]
mean |err| = 0.152
```


| Param    | ST mean | Ref mean | |err| |
| -------- | ------- | -------- | ----- |
| theta[1] | 6.062   | 6.151    | 0.089 |
| theta[2] | 4.916   | 4.940    | 0.023 |
| theta[3] | 3.581   | 3.906    | 0.325 |
| theta[4] | 4.914   | 4.796    | 0.118 |
| theta[5] | 3.636   | 3.614    | 0.022 |
| theta[6] | 3.926   | 4.051    | 0.125 |
| theta[7] | 6.154   | 6.317    | 0.163 |
| theta[8] | 4.464   | 4.884    | 0.420 |
| mu       | 4.348   | 4.411    | 0.063 |
| tau      | 3.774   | 3.602    | 0.172 |


Notes:

- Occupancy is usable across the ladder but piles up at the target level (~0.29).
- The **last bridge** (level 4→5) has low accept (~0.16), consistent with centered funnel geometry when \tau is small.



### Noncentered

```
at_target=429
occupancy ≈ [0.179, 0.145, 0.170, 0.162, 0.159, 0.186]
edge accept ≈ [0.349, 0.487, 0.524, 0.502, 0.449]
mean |err| = 0.132
```


| Param    | ST mean | Ref mean | |err| |
| -------- | ------- | -------- | ----- |
| theta[1] | 6.422   | 6.151    | 0.272 |
| theta[2] | 4.955   | 4.940    | 0.015 |
| theta[3] | 4.174   | 3.906    | 0.268 |
| theta[4] | 4.734   | 4.796    | 0.062 |
| theta[5] | 3.584   | 3.614    | 0.031 |
| theta[6] | 4.232   | 4.051    | 0.181 |
| theta[7] | 6.180   | 6.317    | 0.138 |
| theta[8] | 4.910   | 4.884    | 0.026 |
| mu       | 4.520   | 4.411    | 0.109 |
| tau      | 3.820   | 3.602    | 0.218 |


Notes:

- Flatter occupancy and **healthy accepts on every edge** (~0.35–0.52).
- Same statistical model as centered; better mixing confirms the implementation is geometry-sensitive in the expected way (NCP helps).



### Visual fit

Notebook overlays (reference vs ST) for both parameterizations show overlapping 1D marginals and 2D pairs such as (\mu,\tau) and (\theta_1,\theta_7). Sample counts: ST ~400–700 target-level particles vs 10 000 reference draws, so ST histograms are noisier but aligned in location.

## Mixture and BLR (failure)



### `low_dim_gauss_mix-low_dim_gauss_mix`

```
at_target=0
occupancy = [1, 0, 0, 0, 0, 0]
edge accept = [0, 0, 0, 0, 0]
```

`log π(0) ≈ -5.0×10³` under the unconstrained parameterization — far from \pi_0=\mathcal N(0,I).

### `sblrc-blr`

```
at_target=0
occupancy = [1, 0, 0, 0, 0, 0]
edge accept = [0, 0, 0, 0, 0]
```

`log π(0) ≈ -6.5×10⁵` — even worse overlap with the easy reference.

**Diagnosis:** with only six geometric levels, neighboring tempered densities do not overlap, so lifted ladder jumps reject everywhere. Particles never visit upper levels, so `learn_flow` and local covariance adaptation never see useful mass there. This is a **bridge / schedule / initialization** failure, not evidence that the target densities are wrong (posteriordb references exist and are used for eight schools).

## Comparison to other samplers (same targets)

Qualitative ranking implied by this run (not a matched wall-clock benchmark):

```text
NUTS / Stan HMC  ≳  ST+NICE on 8-schools  ≫  ST+NICE on mix/BLR (fail)
                 ≳  mean-field VI on 8-schools (moments; often biased on τ)
```


| Method                                | Eight schools                               | Mixture / BLR                                | Role vs this experiment                                                                     |
| ------------------------------------- | ------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **NUTS / dynamic HMC**                | Reference-quality; posteriordb draws        | Typically succeeds                           | Upper bound on reliability; your ST means are close but with far fewer effective draws      |
| **ST + neural transport (ours)**      | MAE ~0.13–0.15 after short train            | Ladder dead                                  | Works on moderate hierarchical geometry; current \pi_0+β path too weak for sharp posteriors |
| **RW-MH / plain MCMC (no transport)** | Weaker on centered funnel                   | Often OK on BLR after scaling                | Your noncentered edge accepts suggest flows+tempering help beyond naive target-only RW      |
| **Classic ST / AIS / PT (no flows)**  | Can work with more levels / better schedule | Same overlap failure mode                    | Your hard failures look like this class until flows actually train on upper edges           |
| **Mean-field / Gaussian VI**          | Fast but often biased (\tau, dependence)    | Always returns an approx.; multimodal harder | Opposite failure mode: VI answers always, ST answers only when the ladder mixes             |


**Fair reading:** on this notebook, Krystal’s ST+NICE behaves like a **tempered, transport-assisted MCMC that is promising on textbook hierarchical posteriors**, not yet a general posteriordb competitor to NUTS.

## What the diagnostics say about the implementation


| Mechanism                            | Evidence                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| Lifted ST + \lambda occupancy tuning | Eight schools: non-degenerate occupancy across levels                                 |
| Learned NICE bridges                 | Help when edges already have nonzero accept; cannot create overlap from a dead ladder |
| Per-level covariance RW              | Useful once levels are visited; irrelevant if occupancy is `[1,0,…,0]`                |
| Geometric \pi_0\to\pi path           | Adequate for eight schools; inadequate for mix/BLR under these knobs                  |




## Next steps (suggested)

1. **Better easy / init for hard targets** — whitened or posterior-mode-centered \pi_0; more or adaptive \beta levels.
2. **Matched baselines** — BlackJAX/NumPyro NUTS and mean-field VI on the same four posteriors; report mean RMSE, ESS / wall-clock, and “reached target?”.
3. **Longer budget on eight schools** — more outer iterations and collect rounds to tighten marginal overlays and reduce Monte Carlo error in means.
4. **Only then** expand the posteriordb panel (`arma`, `dogs`, `gp_regr`, …).



## Reproduce

```bash
pip install -e ".[bench]"   # or: pip install posteriordb matplotlib
git clone --depth 1 https://github.com/stan-dev/posteriordb.git third_party/posteriordb
jupyter lab examples/posteriordb_st.ipynb
```

