#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Campaign 3b, MSE arm: distillation on the fixed sector with the same settings as the other loss runs (L=6, layers 4,
# p = 0.01-0.05, 5 seeds, 400k steps, --eval-rkl 2000): 200k steps of MSE on the exact log p, then 200k of NLL.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt
P=0.010,0.020,0.030,0.050
python -u make_train_ps.py --L 6 --ps $P || exit 1
python -u train.py --out /mnt/beegfs/tkumar/runs/closs/mse --ds toricopenpqv3 --L 6 --layers 4 --dropout 0.4 \
    --ps $P --eval-rkl 2000 --distill-steps 200000
