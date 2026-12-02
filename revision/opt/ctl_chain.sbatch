#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:50:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Transfer-learning chain on the fixed sector (L=6, layers 4, dropout 0.4, 400k steps per stage, 5 seeds per stage).
# Stage 1 starts every seed from the best (lowest validation KL) of the Campaign-1 p=0 models that learned the sector;
# each later stage starts every seed from the best model of the previous stage. Stages are runs/ctl/p<p>; a finished
# stage (DONE) is skipped, so resubmitting continues the chain.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt
R=/mnt/beegfs/tkumar/runs; OUT=$R/ctl; mkdir -p $OUT
# samples at the missing 0.005-grid points (train seed 11, test seed 12), made here rather than in a CPU job
N=/mnt/beegfs/tkumar/nqsWeight
if [ ! -e $N/traindata/toricopenpqv3/d=2/measurements_L=6_p=0.015.csv ]; then
  (cd ~/nqsWeight/gen && export OMP_NUM_THREADS=3 && ./gen 6 6 2 100000 11 $N v 0.005 0.01 3 3 traindata \
     && ./gen 6 6 2 100000 12 $N v 0.005 0.01 3 3 testdata) || exit 1
  echo "generated p=0.005,0.015,0.025 $(date)"
fi
python -u make_train_ps.py --split testdata --L 6 --ps 0.005,0.015,0.025 || exit 1
read SRC IDX < <(python - <<'PY'
import json, numpy as np
R = "/mnt/beegfs/tkumar/runs"; c = []
for d in ("c1", "c1_s1", "c1_s2"):
    b = json.load(open(f"{R}/{d}/pqv3_L6_l4/best.json")); v = np.array(b["val_kl"]); k = np.array(b["kl_at_best"])
    c += [(v[s], f"{R}/{d}/pqv3_L6_l4/ckpt_best.pkl", s) for s in range(5) if k[s] < 0.1]   # p=0 models are 0..4
v, path, s = min(c); print(path, s)
PY
)
echo "== stage 0: p=0.000 source $SRC model $IDX"
k=0
for p in 0.005 0.010 0.015 0.020 0.025 0.030 0.035 0.040 0.045 0.050; do
  k=$((k + 1)); out=$OUT/p$p
  if [ ! -f $out/DONE ]; then
    echo "== stage $k: p=$p from $SRC model $IDX  $(date)"
    python -u train.py --out $out --ds toricopenpqv3 --L 6 --layers 4 --dropout 0.4 --ps $p --seeds 5 \
        --steps 400000 --base-key $k --eval-rkl 2000 --init $SRC --init-index $IDX || exit 1
  fi
  read SRC IDX < <(python -c "import json, numpy as np; b = json.load(open('$out/best.json')); print('$out/ckpt_best.pkl', int(np.argmin(b['val_kl'])))")
  python -c "import json; b = json.load(open('$out/best.json')); print('stage $k p=$p: val KL', b['val_kl'], ' report KL', b['kl_at_best'], ' -> next from model $IDX')"
done
echo "chain DONE"
