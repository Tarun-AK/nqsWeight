#!/bin/bash
#SBATCH --partition=h200q
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:50:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# One training run: sbatch --job-name=<name> run.sbatch <train.py args>
# Rerunning the same command after a timeout resumes bit-identically from <out>/state.pkl.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt
echo "== $(hostname) $(date)  args: $*"
python -u train.py "$@"
