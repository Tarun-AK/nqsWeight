#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Continue transfer-chain stages (runs/ctl/p<p>, 400k steps) together in one job, from each stage's own saved state.
# Args: OUT  PS (comma list)  [EXTRA root for more training data]
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt
OUT=$1; PS=$2; EXTRA=$3; R=/mnt/beegfs/tkumar/runs
[ -f $OUT/state.pkl ] || python -u merge_states.py $OUT $(echo $PS | tr , '\n' | sed "s|^|$R/ctl/p|") || exit 1
python -u train.py --out $OUT --ds toricopenpqv3 --L 6 --layers 4 --dropout 0.4 --ps $PS --seeds 5 \
    --steps 650000 --eval-every 50000 --eval-rkl 2000 ${EXTRA:+--extra-train $EXTRA} || exit 1
touch $OUT/DONE
