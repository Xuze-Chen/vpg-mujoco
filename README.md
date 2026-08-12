# HalfCheetah-v5 Training Diagnostics

After finishing the implementation, I ran the baseline on `HalfCheetah-v5` and had four questions about the results. The report below documents the experiments I ran to understand the observed behavior.

## Initial Questions

- **Issue 1: Return drops early in training**
- **Issue 2: Actor loss fluctuates around zero**
- **Issue 3: `v_loss` decreases and then rises**
- **Issue 4: Return fluctuates substantially**

**Baseline v0:** `HalfCheetah-v5`, GAE, `hidden=64×64`, `policy_lr=1e-2`, `log_std=-0.5`, and `batch=5000`. All other parameters were left at their default values.

| Experiment | Issue | Single Change | Observation | Decision |
|---|---|---|---|---|
| `00_seed` | Issue 1: Early return drop | Seed: 0 / 1 / 2 | All three seeds showed an initial decline followed by recovery | The pattern was not specific to a single seed |
| `01_lr_3e-3` | Issues 1/4: Drop and instability | `lr: 1e-2 → 3e-3` | KL dropped from nearly `1` to `0.010`; return was approximately `-257` | I kept this configuration as v1 |
| `01_lr_1e-3` | Issues 1/4: Drop and instability | `lr: 1e-2 → 1e-3` | KL was `0.0035`; late-stage return differed from `3e-3` by only `1.4` | The difference was not distinguishable, so I retained `3e-3` |
| `01_lr_3e-4` | Issues 1/4: Drop and instability | `lr: 1e-2 → 3e-4` | KL was effectively `0` | The updates were too small, so I rejected this setting |
| `02_logstd_0` | Exploration level | `log_std: -0.5 → 0` | Entropy was `8.29`; return was approximately `-639` | Exploration noise was too high, so I rejected this setting |
| `02_logstd_-1` | Exploration level | `log_std: -0.5 → -1` | Entropy was `2.43`; return was approximately `60`, but KL was high | I kept this setting provisionally, pending multi-seed validation |
| `03a_jitter_decomp` | Issue 4: Return variability | Analyzed epochs 0–14 and 35–49 from v0 | Sampling error accounted for only `23.8%` of the early variability but was large enough to explain the observed late-stage variability | Policy changes dominated early; sampling noise dominated later |
| `03b_batch_10k` | Whether a larger batch improves learning | `batch: 5000 → 10000` | Return variability fell from approximately `27` to `19`; final return was approximately `-285` | The curve was smoother, but return did not improve |
| `03b_batch_20k` | Whether a larger batch improves learning | `batch: 5000 → 20000` | Only four epochs were available, making the variability estimate unreliable; final return was approximately `-247` | There was insufficient evidence of improved return |
| `04_width_256` | Network size | `hidden: 64×64 → 256×256` | Initial KL reached `3.78`, and return deteriorated substantially | The updates were too aggressive, so I rejected this configuration |
| `05_vlr_3e-3` | Issue 3: `v_loss` behavior | `v_lr: 1e-3 → 3e-3` | Explained variance (EV) fell from `0.657` to `0.499` | The critic did not improve, so I rejected this change |
| `05_viters_200` | Issue 3: `v_loss` behavior | `v_iters: 80 → 200` | EV was `0.595`, while compute increased by 2.5× | The extra compute provided no benefit, so I rejected this change |
| `06_obs_norm` | Whether observation normalization helps | Observation normalization on / off; both runs used `lam=0.95` | The normalized run remained ahead after 400k steps; at 1M steps, return was `3,674 vs. 2,418`, and EV was `0.98 vs. 0.76` | I treated this as exploratory single-seed evidence; multi-seed validation appears in `08` |
| `07_longrun_200` | Issue 3: `v_loss` decreases and then rises | Used the normalized configuration from `06` (`lam=0.95`) for 200 epochs | Return increased from `18` to `3,586`; `v_loss` rose from `7.3` to `226`, while EV remained near `0.92` and normalized error fell from `0.268` to `0.114` | The rise in `v_loss` came from the larger target scale, not critic degradation |
| `08_factorial_2x2` | `log_std` and observation normalization | 2×2 configuration; 3 seeds and 200 epochs per setting | Over the final 50 epochs, `log_std=-1` improved mean return by about `845 / 1,550` with normalization off / on; at `-1`, normalization improved all three seeds by about `900` on average | I retained `log_std=-1`; normalization showed a positive trend, so I retained it with limited evidence |

## Findings

- **Issue 1: Early return drop**  
  I attribute the early drop primarily to overly aggressive actor updates. Reducing the policy learning rate to `3e-3` brought KL back to a reasonable range, and the initial drop did not recur.

- **Issue 2: Actor loss fluctuating around zero**  
  Because I standardize advantages within each batch, an actor loss near zero is expected. I therefore use return and KL as the primary diagnostics.

- **Issue 3: `v_loss` decreasing and then rising**  
  During the 200-epoch run, EV remained stable while normalized error decreased. I therefore interpret the rise in raw `v_loss` as a consequence of the growing value-target scale, not critic degradation.

- **Issue 4: Large return fluctuations**  
  Early variability came mainly from policy updates. Later variability was dominated by sampling noise because each epoch contained only about six episodes.

Next, I tried to improve return. I selected the two factors that seemed most promising. In the short runs, initializing `log_std` at `-1` was the only change with a clear gain. Observation normalization was motivated by the hypothesis that comparable input scales would make optimization easier. To check whether the gains held across seeds, I tested both in a 2×2 experiment with three seeds and 200 epochs per setting.

## Final Configuration

Based on these experiments, I selected:

- Policy learning rate: `3e-3`
- `log_std`: `-1`
- Batch size: `5000`
- Hidden layers: `64×64`
- gamma / lam：`0.99 / 0.97`
- Critic: `v_lr=1e-3`, `v_iters=80`
- Observation normalization enabled
- Advantage normalization enabled

The full 2×2 results and learning curves are in the **[W&B report: *What actually drives return?*](https://api.wandb.ai/links/xuzechen-university-of-california-berkeley/chx0b11p)**.

With the selected configuration, the policy learned a stable running gait:

![HalfCheetah-v5 policy](videos/halfcheetah.gif)