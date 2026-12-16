# Three curricula, four seeds: replicating the one-pass V-JEPA 2.1 experiment

**Question.** Were the differences between the three curricula in the first experiment real, or a coincidence of one seed and the hardware it ran on? The first experiment is documented in [`../three_curricula_one_epoch_results_Nov_25_2026/report.md`](../three_curricula_one_epoch_results_Nov_25_2026/report.md), and is called "the first report" below. It defines the data, the curricula, the model and the two metrics. This report reuses all of them unchanged.

**What was done.** The three curricula were trained three more times, with seeds 1, 2 and 3. Together with the original seed 239, each curriculum now has four runs. Seed 2 ran on a different GPU type (RTX 3090) from seeds 1 and 3 (RTX 5090). Everything else is identical to the first experiment.

**Short answer.**

| Finding of the first report | Replicated? |
|---|---|
| `low` has a higher held-out loss than `random` | **Yes.** It is higher at every one of the 21 evaluations after step 0, in all 4 seeds, by 0.010 to 0.108. |
| `top`'s held-out loss reaches its minimum mid-pass and then rises, ending well above `random` | **Yes.** The minimum is at 80k–120k clips in every seed. The final loss is 0.044–0.073 above `random` in all 4 seeds. |
| `top` ends with the highest RankMe | **Yes.** At the end, `top`'s RankMe is above `random`'s in all 4 seeds (+9 to +31). `low`'s is also above `random`'s in all 4 (+3 to +35). |
| `random` has a lower loss than `top` from 20k clips on | **No.** The sign depends on the seed. Up to 100k clips the mean difference is within ±0.008, with a seed-to-seed standard deviation of about 0.017. |
| `low` is worst until the end | **Only until about 200k clips.** At the end, `low` and `top` are tied: `low` is lower in 2 of 4 seeds, and the means are 0.550 and 0.553. |

In short: putting the least surprising clips first reliably slows the decrease of held-out loss. Putting the most surprising clips first is indistinguishable from random order for most of the pass. Its held-out loss then rises as its data becomes the least surprising, while its RankMe stays highest. As in the first experiment, none of this is yet a statement about feature quality (Section 6).

Figures: `figures/replicates_heldout.png` and `figures/replicates_vs_random.png` aggregate the seeds; `figures/seed<S>_heldout.png` shows each seed alone. All are explained in Section 4.

---

## 1. What changed relative to the first experiment

| | First experiment | Replicates |
|---|---|---|
| Seeds | 239 | 1, 2, 3 (`meta.seed`) |
| Code | `70b272b` | `99dd6d6` (two changes, below) |
| Data, order, held-out set | | unchanged |
| Model, hyperparameters, schedules | | unchanged |
| Checkpoints kept | the final one only | one every 10,000 clips (21 per run) |
| GPUs | `top`, `low`: RTX 5090. `random`: RTX 5070 Ti | per seed, all three curricula on one GPU type (Section 2) |

**What a seed changes.** `meta.seed` sets the model initialisation and the random crop, temporal window, flip and mask of every training clip. Within one seed, the three curricula start from identical weights: their step-0 evaluations are identical. A given clip gets the same crop and flip in all three curricula, and a given step the same masks. Across seeds, all of these change. The seed does **not** change the data or its order. In particular, the `random` list is the same fixed permutation in every seed (caveat 2).

**Code change 1: the held-out seed is fixed.** Before, the crops and masks of the held-out evaluation were drawn with `meta.seed`. Changing the seed would therefore also have changed the inputs the runs are scored on. A new config key, `eval.seed` (default: `meta.seed`), is set to 239. Every run of both experiments is thus scored on exactly the same 1,000 held-out inputs, and the replicates' numbers are directly comparable with the first experiment's.

**Code change 2: checkpoints are kept.** `meta.save_every_freq: 1` keeps a full checkpoint every 10,000 clips, named by clips seen: `clips010000.pth.tar` … `clips200000.pth.tar`, then `clips207552.pth.tar` at the end of the pass. Section 5 describes them.

---

## 2. Design

A **block** is one seed on one GPU, running all three curricula one after another:

| Seed | GPU (node) | Order the curricula ran in | Slurm job |
|---|---|---|---|
| 1 | RTX 5090 (gpu-06) | `top`, `low`, `random` | 2354 |
| 2 | RTX 3090 (gpu-07) | `low`, `random`, `top` | 2355 |
| 3 | RTX 5090 (gpu-06) | `random`, `top`, `low` | 2354, after seed 1 |
| 239 (first experiment) | RTX 5090 for `top` and `low`, RTX 5070 Ti for `random` | `top` and `random` in parallel, then `low` | 2071, 2072, 2075 |

**Why this design:**

- **Within a block, the curricula differ only in data order.** They have the same seed, the same initial weights and the same GPU type. The comparison that matters, each curriculum against `random`, is therefore made within a block (Figure 2).
- **Across blocks, both the seed and the GPU type change.** A difference that has the same sign in every block survives both kinds of change.
- **The order inside a block is rotated.** No curriculum always runs first or last, in case run position mattered (NFS load, node temperature). It did not affect what was trained, which is deterministic, but it did affect wall time.
- **Two seeds share a GPU type.** Seeds 1 and 3 both ran on the 5090, so the difference between them is seed-to-seed variation alone.
- **Cluster constraint.** Only two jobs per user can be queued or running. Hence two jobs, with seeds 1 and 3 sharing one.

**The runs.** All 9 runs trained the full pass of 12,972 steps (207,552 clips) in a single job without a resume, and ended without error.

| Run | Wall time | | Run | Wall time | | Run | Wall time |
|---|---|---|---|---|---|---|---|
| seed 1 `top` | 2 h 32 min | | seed 2 `top` | 5 h 26 min | | seed 3 `top` | 2 h 24 min |
| seed 1 `low` | 2 h 33 min | | seed 2 `low` | 5 h 18 min | | seed 3 `low` | 2 h 29 min |
| seed 1 `random` | 4 h 54 min | | seed 2 `random` | 6 h 27 min | | seed 3 `random` | 4 h 21 min |

- **Compute speed:** about 0.40 s per step on the 5090 and 1.1 s per step on the 3090.
- **Why `random` takes longer.** On the 5090, `random` waited 250–400 ms per step for data, while `top` and `low` waited about 1–25 ms. `top` and `low` read clips of the same video one after another. `random` reads them scattered over all files, which the NFS server serves more slowly. This affects wall time only, not what was trained.

`results/summary.csv` lists every run, the first experiment's included, with GPU, wall time and the key values below.

---

## 3. Results

### 3.1 Mean over the four seeds

Values are mean ± standard deviation over seeds 239, 1, 2 and 3.

| Clips seen | `top` loss / RankMe | `low` loss / RankMe | `random` loss / RankMe |
|---|---|---|---|
| 10k | 0.561 ± 0.007 / 26 ± 1 | 0.591 ± 0.011 / 26 ± 2 | 0.563 ± 0.004 / 25 ± 1 |
| 20k | 0.525 ± 0.007 / 33 ± 2 | 0.563 ± 0.013 / 27 ± 2 | 0.531 ± 0.016 / 31 ± 2 |
| 50k | 0.503 ± 0.007 / 67 ± 2 | 0.567 ± 0.022 / 53 ± 8 | 0.510 ± 0.018 / 63 ± 2 |
| 100k | 0.494 ± 0.006 / 91 ± 3 | 0.556 ± 0.020 / 83 ± 6 | 0.495 ± 0.017 / 84 ± 5 |
| 150k | 0.500 ± 0.006 / 119 ± 5 | 0.548 ± 0.013 / 113 ± 7 | 0.493 ± 0.015 / 107 ± 6 |
| 207,552 (end) | 0.553 ± 0.010 / 154 ± 4 | 0.550 ± 0.011 / 149 ± 9 | 0.497 ± 0.015 / 135 ± 5 |
| Lowest loss of the pass | 0.494 ± 0.006 | 0.541 ± 0.009 | 0.491 ± 0.016 |

At step 0 the held-out loss is 0.856–0.860 and RankMe 56–58, depending on the seed.

### 3.2 Each curriculum against `random`, within a seed

Figure 2 shows these differences. The table counts how many of the 4 seeds have the curriculum **above** `random`:

| Clips seen | `top` loss | `low` loss | `top` RankMe | `low` RankMe |
|---|---|---|---|---|
| 10k–50k | 2 of 4 | **4 of 4** | 3–4 of 4 | 1 of 4 (from 20k) |
| 60k–190k | 3 of 4 | **4 of 4** | **4 of 4** | 1–3 of 4 (4 of 4 from 170k) |
| 200k–end | **4 of 4** | **4 of 4** | **4 of 4** | **4 of 4** |

**What is robust:**

1. **`low` has a higher loss than `random` throughout.** The gap is largest at 50k–100k clips, about +0.06 on average, and shrinks to about +0.05 at the end. During the first ~130k clips `low`'s RankMe is also mostly below `random`'s, so its higher loss cannot be explained by more spread-out targets.
2. **`top`'s rise at the end.** Over the last 7,552 clips, the least surprising of its list, `top`'s loss rises by 0.020–0.044 in every seed. Over the same clips, `low` and `random` change by at most +0.006.
3. **`top` has a higher RankMe than `random`** in every seed at every evaluation from 30k clips on.

**What is not robust:**

1. **`top` against `random` before the last 10k clips.** The mean difference is slightly negative in the first half of the pass (−0.008 at 30k clips, −0.001 at 100k). It then turns slightly positive and grows (+0.007 at 150k, +0.023 at 200k). At no point before 200k clips do all four seeds agree, and the seed-to-seed standard deviation of the difference is about 0.017. The first report's statement that `random` is lowest from 20k clips on came from seed 239, where `random` happened to be the best of its four seeds.
2. **The ranking of `low` and `top` at the end.** `low` is lower in seeds 1 and 3, `top` in seeds 239 and 2.

### 3.3 Comparison at matched RankMe

A run with more spread-out targets is harder to predict, so loss is compared here at equal RankMe, as in the first report (Section 7.3 there). For each run, the loss is linearly interpolated at the point where its RankMe first reaches the given value. Values are the mean of the four seeds, with the per-seed values in brackets (239, 1, 2, 3):

| RankMe | `top` | `low` | `random` |
|---|---|---|---|
| 60 | 0.510 [0.503, 0.515, 0.517, 0.503] | 0.565 [0.592, 0.568, 0.540, 0.561] | 0.512 [0.494, 0.505, 0.515, 0.533] |
| 80 | 0.496 [0.491, 0.496, 0.505, 0.493] | 0.557 [0.581, 0.562, 0.540, 0.544] | 0.496 [0.478, 0.491, 0.491, 0.521] |
| 100 | 0.495 [0.491, 0.493, 0.503, 0.492] | 0.550 [0.567, 0.555, 0.543, 0.535] | 0.493 [0.480, 0.487, 0.487, 0.517] |
| 120 | 0.500 [0.497, 0.498, 0.507, 0.499] | 0.545 [0.555, 0.550, 0.546, 0.531] | 0.493 [0.485, 0.489, 0.485, 0.515] |

At matched RankMe, `low` is about 0.05 worse than the other two in every seed. `top` and `random` are equal within seed-to-seed variation.

### 3.4 Seed and GPU variation

- **Seed-to-seed spread.** After 10k clips, the standard deviation over seeds of one curriculum's held-out loss is:
  - 0.005–0.007 for `top` (0.010 at the end);
  - 0.010–0.024 for `low`;
  - 0.015–0.019 for `random`.

  Differences between single runs smaller than about 0.02 are therefore not interpretable without replicates.
- **The largest single-run deviations are not on the 3090.** Averaged over all evaluations, they are seed 3's `random` (+0.029 above the mean of the other three seeds) and seed 239's `low` (+0.024). Both ran on the 5090. Seeds 1 and 3 share a GPU type, yet differ from each other as much as from seed 2.
- **The 3090 block (seed 2) shows no consistent offset.** Its average deviation from the other seeds is +0.010 for `top`, −0.012 for `low` and −0.003 for `random`. For RankMe it is +4, +8 and −7. These are within the range of the 5090 seeds' deviations and have no common sign. With one block per GPU type, a small GPU effect cannot be separated from seed variation; any GPU effect is not larger than the seed effect.

---

## 4. The figures

The metrics are defined precisely in Section 6 of the first report. In brief:

- **Held-out loss:** the V-JEPA prediction loss on 1,000 fixed clips from 30 videos that no run trained on. It is the L1 distance between the predictor's output and the run's own target-encoder features at the masked positions. Lower is better prediction, but the targets are each run's own.
- **RankMe:** the effective rank of the target encoder's clip features (last level, mean-pooled; a 1000 × 768 matrix). It is the exponential of the entropy of the normalised singular values. It ranges from 1 to 768, higher means the features use more dimensions, and a fall signals collapse.

Both are measured every 10,000 clips and at the end of the pass, on identical inputs in every run.

**`figures/replicates_heldout.png`.** Left: held-out loss. Right: held-out RankMe. For each curriculum, the thin lines are the four seeds and the bold line is their mean. The y-axis of the loss panel is cropped, so step 0 is off the top. The jump in the last segment of `top` is caused by its final 7,552 clips (3.2).

**`figures/replicates_vs_random.png`.** For each seed, each curriculum's value minus `random`'s value under the same seed. This removes what a seed does to all three curricula alike. The thin lines are the four seeds and the bold line is their mean. Above zero means a higher loss (left) or a higher RankMe (right) than `random`. This is the figure that answers "is it a coincidence": a difference is robust where all thin lines are on the same side of zero.

**`figures/seed<S>_heldout.png`, for seeds 239, 1, 2 and 3.** These have the same two panels as `replicates_heldout.png`, but for one seed alone, with its three curricula and the GPU named in the title. The axes are identical in all four figures, so they can be compared directly. `seed239_heldout.png` shows the same data as the first report's figures.

---

## 5. Checkpoints

Every replicate run kept a checkpoint every 10,000 clips: 21 per run and 189 in total, 321.5 GB. They are at

```
/data/asem.a.abdelaziz/gp-2027a/runs/replicates/seed<S>/vitb16-ego4d-<curriculum>/clipsNNNNNN.pth.tar
```

`results/checkpoints.csv` lists every file with its seed, curriculum, clips seen and size. `clips207552.pth.tar` is the end of the pass and identical in content to `latest.pth.tar` in the same folder. The number in a name matches the `clips_seen` column of that run's `eval_r0.csv`, so each checkpoint's held-out loss and RankMe can be looked up.

Each file is a `torch.save` dictionary with these keys:

- `encoder`, `target_encoder` and `predictor`: state dicts. The encoders are ViT-B/16 with 86.8M parameters each; the predictor has 26.3M.
- `opt` and `scaler`: optimiser state, so training can be continued from any checkpoint.
- `epoch` (in units of 625 steps), `loss`, `batch_size`, `world_size` and `lr`.

Encoder keys are prefixed `module.backbone.` (the DistributedDataParallel and multi-modal wrappers). For a frozen-feature evaluation, the encoder normally used is `target_encoder`, the EMA encoder.

The first experiment's runs (seed 239) kept only the final checkpoint, at `runs/vitb16-ego4d-<curriculum>/latest.pth.tar`.

---

## 6. Caveats

The caveats of the first report still apply, except the two this experiment addressed: one seed, and two GPU types within a comparison.

1. **Four seeds give consistency, not significance.** "4 of 4 seeds" is the strongest evidence four seeds can give, but a sign test on 4 seeds cannot reach p < 0.05 (two-sided p = 0.125). The robust findings in 3.2 are robust because they hold in every seed at many consecutive evaluations, and because their size (0.05–0.06) is several times the seed spread (0.01–0.02).
2. **The `random` order is the same in every seed.** The seed changes the initialisation, crops and masks, not the permutation. The replicates therefore measure variation over seeds for one random order, not over random orders.
3. **Seed 239's `random` ran on a different GPU type (5070 Ti) from its `top` and `low` (5090).** Section 3.4 shows the GPU effect is below seed variation, so this block is kept, but it is not as clean as the other three.
4. **GPU type and seed are confounded across blocks.** Only seed 2 ran on the 3090. The design shows that the curriculum differences hold on both GPU types. It cannot measure a GPU effect on its own.
5. **Still no target-independent evaluation.** Held-out loss is scored against each run's own target encoder. Section 3.3 controls for target spread only approximately. Statements about feature quality need a frozen-feature probe; the checkpoints in Section 5 were kept for that.
6. **Hyperparameters were still tuned on the `random` list** (caveat 3 of the first report). This can favour `random` and was not addressed.
7. **The held-out set is still 1,000 clips from 30 videos.** It was kept so that all runs are scored on the same inputs. Its effective sample size is close to 30 videos.
8. **Surprise and footage quality are still entangled.** Dark and static clips sit at the low-surprise end, which is where `low` starts and `top` ends (caveat 5 of the first report).

---

## 7. Reproducing

**Code.** The code is branch `curriculum-prep`, commit `1dbdcc6`. It is the first report's patch plus `code/replicates.patch`, three commits:

- `99dd6d6`: the fixed held-out seed, the per-10k checkpoints and `scripts/train/replicate.sbatch`;
- `1fd21b9` and `1dbdcc6`: `scripts/analysis/plot_replicates.py`.

If the branch is gone, rebuild it from `main`:

```bash
git checkout -b curriculum-prep 1b60c66
git am training_n_experiments_results/three_curricula_one_epoch_results_Nov_25_2026/code/curriculum-prep.patch
git am training_n_experiments_results/three_curricula_seed_replicates_Dec_09_2026/code/replicates.patch
```

This was verified to give exactly the tree of `1dbdcc6` (`18551836…`).

**Data and environment.** Exactly as in Appendix A of the first report.

**Training.** Run from the repository root of that branch:

```bash
sbatch --nodelist=gpu-06 --gres=gpu:rtx5090:1 --time=1-00:00:00 scripts/train/replicate.sbatch 1:top,low,random 3:random,top,low
sbatch --nodelist=gpu-07 --gres=gpu:rtx3090:1 --time=1-06:00:00 scripts/train/replicate.sbatch 2:low,random,top
```

The script writes to `runs/replicates/seed<S>/vitb16-ego4d-<c>/`. It skips runs that already finished and resumes unfinished ones from their last checkpoint. GPU training is not bitwise deterministic, so a rerun reproduces the curves closely but not exactly.

**Figures.**

```bash
python scripts/analysis/plot_replicates.py --out-dir figures
```

This reads the run folders on `/data`. The same data are in `results/`.

---

## 8. Contents of this folder

| Path | What it is |
|---|---|
| `report.md` | this document |
| `figures/replicates_heldout.png`, `figures/replicates_vs_random.png` | the two aggregate figures (Section 4) |
| `figures/seed{239,1,2,3}_heldout.png` | held-out loss and RankMe of each seed alone (Section 4) |
| `results/summary.csv` | one row per run, all 12 runs including seed 239: GPU, wall time, loss at step 0, 100k and end, lowest loss and where, RankMe at 100k and end |
| `results/seed<S>/<curriculum>/eval_r0.csv` | held-out evaluations of each replicate run (the data behind the figures) |
| `results/seed<S>/<curriculum>/log_r0.csv.gz` | per-step training log of each replicate run |
| `results/seed<S>/<curriculum>/config.yaml` | the exact resolved config of each replicate run |
| `results/seed<S>/<curriculum>/gpu.txt` | the job, node and GPU each run trained on |
| `results/checkpoints.csv` | inventory of the 189 checkpoints (Section 5) |
| `configs/base_vitb16-pretrain-256px-16f.yaml` | the base config at `99dd6d6` |
| `code/replicates.patch` | the code changes since the first experiment (Section 7) |
| `code/replicate.sbatch` | copy of the run script |

The seed-239 results are in the first report's folder, under `results/<curriculum>/`.
