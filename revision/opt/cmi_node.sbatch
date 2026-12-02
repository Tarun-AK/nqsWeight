#!/bin/bash
#SBATCH --partition=defq
#SBATCH --job-name=cminode
#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# defq allocates whole 80-core nodes, so the one-task-per-(L,p) arrays (cmi.sbatch, cmi_std.sbatch) ran 1 core per node.
# This runs the remaining (L, p) tasks of both on one node, 80 at a time, slowest first. Task list: one line per task,
#   L P OUT_JSON GEOMS   (GEOMS = "-" for the default strip + annulus set, else a --geoms list)
# Submit on the login node:  bash -lc 'module load slurm; sbatch ~/nqsWeight/opt/cmi_node.sbatch TASKFILE'
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ~/nqsWeight/opt
echo "== $(hostname) $(date)  $(wc -l < $1) tasks"
xargs -P 80 -L 1 bash -c 'g=""; [ "$3" != "-" ] && g="--geoms $3"; python -u cmi_surface.py $0 $1 $2 --root /mnt/beegfs/tkumar/nqsWeight $g > ${2%.json}.log 2>&1 || echo "FAILED $0 $1 $3"' < $1
echo "== done $(date)"
