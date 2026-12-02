#!/bin/bash
#SBATCH --partition=h200q
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:50:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Campaign 4, SGD+noise arm: re-measure SGD's own gradient noise at dropout 0.4, inject 3x that, train.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt; OUT=/mnt/beegfs/tkumar/runs/c4/sgd_noise; mkdir -p $OUT
[ -f $OUT/noise.txt ] || python -u calib_noise.py --L 6 --layers 3 --dropout 0.4 --lr 3e-3 | grep CALIB > $OUT/noise.txt
SIG=$(python -c "import json; print(3*float(json.loads(open('$OUT/noise.txt').read().split('CALIB ',1)[1])['sigma_mb_warm']))")
echo "== sigma_mb x 3 = $SIG"
python -u train.py --out $OUT --ds toricopenpquv3 --L 6 --layers 3 --dropout 0.4 --ps fine --optimizer sgd_noise --lr 3e-3 --noise $SIG
