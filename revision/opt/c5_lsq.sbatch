#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:50:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Campaign 5: lsq_snr.py on each RUN_DIR:LABEL argument, at p = 0, 0.01, 0.03, 0.05, 0.08, 0.11, 0.15 and every
# saved checkpoint. Results go to runs/c5/lsq/LABEL/lsq_snr.json; the training runs themselves are not touched.
module load python/3.11; source ~/nqsWeight/.gpuvenv/bin/activate; export TMPDIR=/tmp
cd ~/nqsWeight/opt
for rl in "$@"; do
  run=${rl%%:*}; label=${rl##*:}; out=/mnt/beegfs/tkumar/runs/c5/lsq/$label
  [ -f $out/DONE ] && { echo "skip $label (done)"; continue; }
  echo "== $(hostname) $(date)  $label <- $run"
  python -u lsq_snr.py --run $run --out $out --ps 0.000,0.010,0.030,0.050,0.080,0.110,0.150 --steps all && touch $out/DONE
done
