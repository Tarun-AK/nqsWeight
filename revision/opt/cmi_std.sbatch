#!/bin/bash
#SBATCH --partition=defq
#SBATCH --job-name=cmistd
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-115
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%A_%a.out
# Exact CMI I(A:C|B) of the mixed-sector target, standard strip only (A = column 0, C = column L-1, B between), all 100k test samples.
# One task per (L, p): L = 4, 6, 8, 10 x the 29 test-set p values. CPU only.
# Submit on the login node:  bash -lc 'module load slurm; sbatch ~/nqsWeight/opt/cmi_std.sbatch'
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PS=(0.000 0.010 0.020 0.030 0.035 0.040 0.045 0.050 0.055 0.060 0.065 0.070 0.075 0.080 0.085 0.090 0.095 0.100 0.105 0.110 0.115 0.120 0.130 0.140 0.150 0.160 0.170 0.180 0.190)
LS=(4 6 8 10)
L=${LS[$((SLURM_ARRAY_TASK_ID / 29))]}; P=${PS[$((SLURM_ARRAY_TASK_ID % 29))]}
cd ~/nqsWeight/opt
echo "== $(hostname) $(date)  L=$L p=$P"
python -u cmi_surface.py $L $P /mnt/beegfs/tkumar/runs/cmi/L${L}_p${P}_std.json --root /mnt/beegfs/tkumar/nqsWeight --geoms strip_std
