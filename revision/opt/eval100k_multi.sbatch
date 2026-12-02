#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Several eval100k.py workers sharing one GPU: args = list files, one worker each.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4
cd ~/nqsWeight/opt
for f in "$@"; do python -u eval100k.py $f > $f.log 2>&1 & done
wait; cat "${@/%/.log}"
