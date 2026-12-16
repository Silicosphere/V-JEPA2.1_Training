# Training runs and experiment results

Each folder records one finished experiment. Its `report.md` describes the design, the decisions, the results and the caveats, with enough code and configuration to rebuild it.

| Folder | Experiment | Finished |
|---|---|---|
| [`three_curricula_one_epoch_results_Nov_25_2026/`](three_curricula_one_epoch_results_Nov_25_2026/report.md) | V-JEPA 2.1 ViT-B/16 pretrained from scratch on Ego4D for one pass under three data orders (`top`, `low`, `random` by surprise); one seed. Also documents the data filtering, the held-out set and the batch-size/LR sweep. | 2026-11-25 |
| [`three_curricula_seed_replicates_Dec_09_2026/`](three_curricula_seed_replicates_Dec_09_2026/report.md) | The same experiment repeated with seeds 1, 2 and 3 on RTX 5090 and RTX 3090, giving four seeds per curriculum. It shows which differences hold in every seed. Checkpoints kept every 10k clips. | 2026-12-09 |
