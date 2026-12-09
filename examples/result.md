# PosteriorDB ST + Neural Transport — Results

Experiment notebook: `[posteriordb_st.ipynb](posteriordb_st.ipynb)`  
Method: CRAFT-style Simulated Tempering with learned NICE bridges (`krystal.tempering.Pipeline`)  
Targets: JAX unconstrained log-densities in `krystal.targets.posteriordb`  
Reference: posteriordb gold-standard draws (Stan HMC)  
Rerun: after schedule/strategy updates (`feat/learn-intermediate-parameters`)

## Setup


| Knob                     | Value (smoke run)                                           |
| ------------------------ | ----------------------------------------------------------- |
| Levels                   | 6 (eight schools); **20** (gauss mix, `sblrc-blr`)          |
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


| Posterior                                 | dim | levels | `at_target` | mean |err| | Ladder status                    |
| ----------------------------------------- | --- | ------ | ----------- | ---------- | -------------------------------- |
| `eight_schools-eight_schools_centered`    | 10  | 6      | 1512        | **0.192**  | mixes; last edge weak            |
| `eight_schools-eight_schools_noncentered` | 10  | 6      | 462         | **0.227**  | mixes; occupancy a bit uneven    |
| `low_dim_gauss_mix-low_dim_gauss_mix`     | 5   | 20     | 0           | —          | **stuck at level 0** (tiny AR₀)  |
| `sblrc-blr`                               | 6   | 20     | 0           | —          | **stuck at level 0**             |


**Takeaway:** ST + neural transport still recovers eight-schools posterior means in the right ballpark under a short budget (MAE ~0.19–0.23). Raising hard targets to 20 levels does **not** fix gauss-mix / BLR — particles remain at \pi_0 (mix shows only a tiny first-edge accept ≈0.03).

## Eight schools (success)



### Centered

```
at_target=1512
occupancy ≈ [0.142, 0.150, 0.131, 0.128, 0.062, 0.388]
edge accept ≈ [0.532, 0.471, 0.470, 0.286, 0.137]
mean |err| = 0.192
```


| Param    | ST mean | Ref mean | |err| |
| -------- | ------- | -------- | ----- |
| theta[1] | 6.111   | 6.151    | 0.039 |
| theta[2] | 4.695   | 4.940    | 0.245 |
| theta[3] | 3.689   | 3.906    | 0.216 |
| theta[4] | 4.627   | 4.796    | 0.169 |
| theta[5] | 3.317   | 3.614    | 0.297 |
| theta[6] | 3.857   | 4.051    | 0.194 |
| theta[7] | 6.095   | 6.317    | 0.222 |
| theta[8] | 4.916   | 4.884    | 0.032 |
| mu       | 4.224   | 4.411    | 0.186 |
| tau      | 3.926   | 3.602    | 0.324 |


Notes:

- More target-level samples than the previous smoke run (`at_target` 1512 vs ~700), with occupancy still piled at the cold level (~0.39) and a dip at level 4 (~0.06).
- The **last bridge** (level 4→5) remains the weakest accept (~0.14), consistent with centered funnel geometry when \tau is small.
- Mean |err| is slightly worse than the prior writeup (0.192 vs 0.152) under the updated schedule strategy — still the right scale vs Stan means.



### Noncentered

```
at_target=462
occupancy ≈ [0.174, 0.175, 0.146, 0.170, 0.084, 0.252]
edge accept ≈ [0.528, 0.602, 0.535, 0.385, 0.310]
mean |err| = 0.227
```


| Param    | ST mean | Ref mean | |err| |
| -------- | ------- | -------- | ----- |
| theta[1] | 6.692   | 6.151    | 0.542 |
| theta[2] | 5.426   | 4.940    | 0.486 |
| theta[3] | 4.038   | 3.906    | 0.132 |
| theta[4] | 5.048   | 4.796    | 0.252 |
| theta[5] | 3.459   | 3.614    | 0.156 |
| theta[6] | 4.248   | 4.051    | 0.197 |
| theta[7] | 6.331   | 6.317    | 0.014 |
| theta[8] | 4.999   | 4.884    | 0.115 |
| mu       | 4.551   | 4.411    | 0.141 |
| tau      | 3.842   | 3.602    | 0.240 |


Notes:

- Edge accepts stay healthier than centered (~0.31–0.60), including the last bridge.
- Occupancy is less flat than the previous run (dip at level 4, pile at target ~0.25).
- Mean |err| rose vs the prior writeup (0.227 vs 0.132); several `theta` means are noisier with only 462 target particles.



### Visual fit

Notebook overlays (reference vs ST) for both parameterizations show overlapping 1D marginals and 2D pairs such as (\mu,\tau) and (\theta_1,\theta_7). Sample counts: ST ~460–1500 target-level particles vs 10 000 reference draws, so ST histograms are noisier but aligned in location.

## Mixture and BLR (failure)



### `low_dim_gauss_mix-low_dim_gauss_mix` (20 levels)

```
at_target=0
occupancy = [1, 0, 0, …, 0]   # length 20
edge accept ≈ [0.032, 0, 0, …, 0]
```

`log π(0) ≈ -5.0×10³` under the unconstrained parameterization — far from \pi_0=\mathcal N(0,I).  
Only the first edge shows any accept (~3%); particles still never leave level 0.

### `sblrc-blr` (20 levels)

```
at_target=0
occupancy = [1, 0, 0, …, 0]   # length 20
edge accept = [0, 0, …, 0]
```

`log π(0) ≈ -6.5×10⁵` — even worse overlap with the easy reference. Extra levels alone do not create a usable bridge.

**Diagnosis:** denser geometric ladders help only if neighboring tempered densities overlap. Here \pi_0 is still too far from the posterior; lifted jumps stay rejected, so `learn_flow` / local covariance never see upper-level mass. Failure mode is **bridge / init / schedule**, not wrong target densities.

## Comparison to other samplers (same targets)

Qualitative ranking implied by this run (not a matched wall-clock benchmark):

```text
NUTS / Stan HMC  ≳  ST+NICE on 8-schools  ≫  ST+NICE on mix/BLR (fail)
                 ≳  mean-field VI on 8-schools (moments; often biased on τ)
```


| Method                                | Eight schools                               | Mixture / BLR                                | Role vs this experiment                                                                     |
| ------------------------------------- | ------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **NUTS / dynamic HMC**                | Reference-quality; posteriordb draws        | Typically succeeds                           | Upper bound on reliability; your ST means are close but with far fewer effective draws      |
| **ST + neural transport (ours)**      | MAE ~0.19–0.23 after short train            | Ladder dead even at 20 levels                | Works on moderate hierarchical geometry; current \pi_0+β path too weak for sharp posteriors |
| **RW-MH / plain MCMC (no transport)** | Weaker on centered funnel                   | Often OK on BLR after scaling                | Noncentered edge accepts still look healthier than centered                                 |
| **Classic ST / AIS / PT (no flows)**  | Can work with more levels / better schedule | Same overlap failure mode                    | Hard failures look like this class until flows train on upper edges                         |
| **Mean-field / Gaussian VI**          | Fast but often biased (\tau, dependence)    | Always returns an approx.; multimodal harder | Opposite failure mode: VI answers always, ST answers only when the ladder mixes             |


**Fair reading:** on this notebook, Krystal’s ST+NICE behaves like a **tempered, transport-assisted MCMC that is promising on textbook hierarchical posteriors**, not yet a general posteriordb competitor to NUTS.

## What the diagnostics say about the implementation


| Mechanism                            | Evidence                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| Lifted ST + \lambda occupancy tuning | Eight schools: non-degenerate occupancy across levels                                 |
| Learned NICE bridges                 | Help when edges already have nonzero accept; cannot create overlap from a dead ladder |
| Per-level covariance RW              | Useful once levels are visited; irrelevant if occupancy is `[1,0,…,0]`                |
| Geometric \pi_0\to\pi path           | Adequate for eight schools; inadequate for mix/BLR even with 20 levels                |
| More levels alone                    | Mix/BLR still stuck — need better \pi_0 / adaptive β / whitening, not only denser β   |




## Next steps (suggested)

1. **Better easy / init for hard targets** — whitened or posterior-mode-centered \pi_0; adaptive \beta (e.g. max step with AR ≥ τ), not only more geometric levels.
2. **Matched baselines** — BlackJAX/NumPyro NUTS and mean-field VI on the same four posteriors; report mean RMSE, ESS / wall-clock, and “reached target?”.
3. **Longer budget on eight schools** — more outer iterations and collect rounds to tighten marginal overlays and reduce Monte Carlo error in means (especially noncentered).
4. **Only then** expand the posteriordb panel (`arma`, `dogs`, `gp_regr`, …).



## Reproduce

```bash
pip install -e ".[bench]"   # or: pip install posteriordb matplotlib
git clone --depth 1 https://github.com/stan-dev/posteriordb.git third_party/posteriordb
jupyter lab examples/posteriordb_st.ipynb
```
