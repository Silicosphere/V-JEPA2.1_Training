#!/bin/bash
# Replicates of the three-curricula experiment: for each SEED:ORDER block, train
# the three curricula one after another on this job's GPU with meta.seed = SEED.
#   sbatch [GPU options] scripts/train/replicate.sbatch 1:top,low,random [3:random,top,low ...]
# A block is one seed on one GPU, so within a block the curricula differ only in
# data order; across blocks both the seed and the GPU change. The order inside a
# block is rotated between blocks so that no curriculum always runs first.
# The seed changes the model initialisation and the training crops, flips and
# masks. The held-out evaluation keeps eval.seed (239), so every run is scored on
# the same inputs as the original runs.
# Output: runs/replicates/seed<SEED>/vitb16-ego4d-<curriculum>/ with eval_r0.csv,
# log_r0.csv, latest.pth.tar and a checkpoint every 10,000 clips
# (clipsNNNNNN.pth.tar). Finished runs are skipped and unfinished ones resume from
# their last checkpoint, so a stopped job is continued by resubmitting it.
# Placement used (submit from the repository root):
#   sbatch --nodelist=gpu-06 --gres=gpu:rtx5090:1 --time=1-00:00:00 scripts/train/replicate.sbatch 1:top,low,random 3:random,top,low
#   sbatch --nodelist=gpu-07 --gres=gpu:rtx3090:1 --time=1-06:00:00 scripts/train/replicate.sbatch 2:low,random,top
#SBATCH --job-name=vjepa-replicates
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=logs/replicates-%x-%j.out

set -euo pipefail
[ $# -ge 1 ] || { echo "usage: sbatch replicate.sbatch SEED:c1,c2,c3 [...]"; exit 1; }
module load FFmpeg/7.0.2-GCCcore-13.3.0
export PYTHONPATH="$PWD" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/asem.a.abdelaziz/gp-2027a/myenv/bin/python
BASE=configs/train_2_1/ego4d/vitb16-pretrain-256px-16f.yaml
LISTS=/data/asem.a.abdelaziz/gp-2027a/ego4d_lists_filtered
FINAL_CLIPS=207552  # clips trained in one pass (207,562 minus the dropped partial batch)
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "job $SLURM_JOB_ID on $(hostname): $GPU"
echo "commit $(git -c safe.directory='*' rev-parse --short HEAD) $(git -c safe.directory='*' status --porcelain | grep -q . && echo '(uncommitted changes)')"

for BLOCK in "$@"; do
  SEED="${BLOCK%%:*}"
  for CURRICULUM in $(echo "${BLOCK#*:}" | tr , ' '); do
    case "$CURRICULUM" in top|low|random) ;; *) echo "unknown curriculum $CURRICULUM"; exit 1 ;; esac
    RUN=/data/asem.a.abdelaziz/gp-2027a/runs/replicates/seed$SEED/vitb16-ego4d-$CURRICULUM
    if [ -f "$RUN/eval_r0.csv" ] && awk -F, -v n=$FINAL_CLIPS '$2==n {f=1} END {exit !f}' "$RUN/eval_r0.csv"; then
      echo "seed $SEED $CURRICULUM: already finished, skipping"; continue
    fi
    for _ in 1 2 3; do mkdir -p "$RUN" 2>/dev/null && break; sleep 2; done
    echo "$(date -Is) job $SLURM_JOB_ID $(hostname) $GPU" >> "$RUN/gpu.txt"
    $PY - "$BASE" "$LISTS/ego4d_$CURRICULUM.csv" "$RUN" "$SEED" <<'EOF'
import sys, yaml
base, lst, run, seed = sys.argv[1:]
c = yaml.safe_load(open(base))
c["data"]["datasets"] = [lst]
c["data"]["num_workers"] = 12
c["folder"] = run
c["meta"]["seed"] = int(seed)
assert c["eval"]["seed"] == 239
yaml.safe_dump(c, open(f"{run}/config.yaml", "w"), sort_keys=False)
EOF
    LOG="$RUN/train-$SLURM_JOB_ID.log"
    echo "$(date -Is) seed $SEED $CURRICULUM: training, log $LOG"
    $PY -m app.main --fname "$RUN/config.yaml" --devices cuda:0 > "$LOG" 2>&1 || true
    grep -hE "starting at row|held-out" "$LOG" | tail -n 2
    # app.main runs training in a child process and exits 0 even when it crashed
    if grep -q Traceback "$LOG"; then echo "CRASHED: see $LOG"; exit 1; fi
  done
done
echo "$(date -Is) all blocks done"
