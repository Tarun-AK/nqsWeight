#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# SNR (lsq_snr.py) on all 100k test samples (rows 0..100k) for the mixed-sector AdaBelief runs, every checkpoint.
# Args: task files, one worker each; each line "L p" -> runs/c5/lsq100k/adab_L<L>_l4_mixed/p<p>/lsq_snr.json
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
cd ~/nqsWeight/opt; R=/mnt/beegfs/tkumar/runs
work() { while read L p; do out=$R/c5/lsq100k/adab_L${L}_l4_mixed/p$p; [ -f $out/DONE ] && continue
  python -u lsq_snr.py --run $R/c1/pquv3_L${L}_l4 --out $out --ps $p --steps all --row0 0 --n 100000 && touch $out/DONE
  echo "done L=$L p=$p $(date +%T)"; done < $1; }
for f in "$@"; do work $f > $f.log 2>&1 & done
wait; cat "${@/%/.log}"
