#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# KL of saved checkpoints on all 100k test samples: python eval100k.py LIST (lines: run step out)
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt && python -u eval100k.py $1
