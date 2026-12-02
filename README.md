# nqsWeight

Code for the paper "Unlearnable phases of matter" (T. A. Kumar, Y. Zou, A.-R. Negari, R. G. Melko and T. H. Hsieh).

The datasets and the data behind the figures are archived on Zenodo, https://doi.org/10.5281/zenodo.24761646.
Extract the dataset archives at the root of this repository (they unpack into `traindata/` and `testdata/`)
and `figure_data.tar.gz` inside `revision/`.

## System requirements

- Python 3.11 with the packages pinned in `requirements.txt`: JAX 0.5.2, Flax 0.10.4, Optax 0.2.4,
  NetKet 3.16.1, NumPy 2.1.3, SciPy 1.15.2, pandas 2.2.3 and matplotlib 3.10.1.
- Tested on macOS 26.6 (Apple M3, CPU only) and on Ubuntu 22.04 with NVIDIA H200 GPUs
  (the same versions plus `jax-cuda12-plugin` 0.5.1).
- No non-standard hardware is required. The demo and the plotting scripts run on a laptop. The training runs
  of the paper were done on GPUs, and a GPU is recommended for lattice sizes above L = 6.
- The original training scripts (`toricTrainer.py`, `isingTrainer.py`) also use `ray`, and
  `models/tensorNetwork.py` uses `quimb` and `networkx`. These are not needed for the demo or for `revision/`.

## Installation

```
git clone https://github.com/Tarun-AK/nqsWeight.git
cd nqsWeight
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
export NQS_ROOT=$PWD
```

Installation takes about 1.5 minutes on a laptop with a fast connection. For GPU runs, install the JAX CUDA
plugin that matches your drivers as described in the JAX documentation.

## Demo

`demo/data` holds a small sample of the surface-code loop ensemble without a fixed logical sector at L = 4:
20,000 training samples and 6,000 test samples with their exact probabilities, at error rates 0.05 and 0.15.
The following trains two random initializations of a small residual CNN at each error rate for 3,000 steps
and evaluates the KL divergence to the exact distribution on the test samples.

```
.venv/bin/python revision/opt/train.py --ds toricopenpquv3 --L 4 --layers 2 --ps 0.050,0.150 \
    --data-root demo/data --seeds 2 --steps 3000 --n-val 1000 --n-eval 5000 --out demo/out
```

Expected output: one line per evaluation step with the test KL divergence averaged over seeds for each
error rate, falling from about 12 and 8 at the start to about 3.3 and 1.2 at step 3000,

```
step    3000       159s  KL/p: 3.263 1.157  | gap mean +0.0216 max +0.0365
DONE
```

and the files `kl.jsonl` (KL of every model at every evaluation step), `config.json`, `loss.npy` and the
checkpoints `ckpt_step<N>.pkl` in `demo/out`. The last digits can differ between machines.
Run time is about 3 minutes on a laptop CPU (Apple M3).

## Instructions for use

`revision/opt/train.py` trains on samples of a 2D binary distribution on the surface-code lattice. To use
your own samples, put them in the layout of the datasets under the name `toricopenpquv3`:
`<root>/traindata/toricopenpquv3/d=2/measurements_L=<L>_p=<p>.csv`, with one sample per row and spins
as +1 and -1 separated by spaces, and the test samples with their exact probabilities in
`<root>/testdata/toricopenpquv3/d=2/measurements_L=<L>_p=<p>.csv` and `ps_L=<L>_p=<p>.csv`. Then run the
script with `--data-root <root>`. `python revision/opt/train.py --help` lists the options for the system
size, depth, width, optimizer, batch size, dataset size and loss.

`revision/README.md` describes every script used for the revised numerics and lists which script
produces which figure of the paper, with the commands to reproduce them.

## License

MIT, see `LICENSE`.

## What this repo contains

This project is built around NetKet/JAX training code, custom variational-state reconstruction logic, model definitions, and data generation scripts.

## Main folders

- `models/` - model definitions:
  - `models/lstm.py`
  - `models/mpdoRnn.py`
  - `models/tensorNetwork.py`
  - `models/tensorNetworkOld.py`
  - `models/transformer.py`
  - `models/vanilla.py`
  - `models/__init__.py`
- `dataGeneration/` - dataset generation scripts and helpers:
  - `dataGeneration/Ising_GS_symmetric.jl`
  - `dataGeneration/anyonProbability.jl`
  - `dataGeneration/evolMPS.jl`
  - `dataGeneration/main`
  - `dataGeneration/sampling.jl`
  - `dataGeneration/toricGenerator.cpp`
  - `dataGeneration/toricGeneratorObc.cpp`
  - `dataGeneration/obcLoopContractibleV3.py`
  - `dataGeneration/obcLoopNoLogicalV3.py`

## Key files

- `regularizedQSR.py` - custom `QSR` training driver with a variance-reduction style objective.
- `toricTrainer.py` - training script for toric/surface-code style experiments.
- `isingTrainer.py` - training script for 1D Ising experiments.
- `weightStructure.py` - utilities for Walsh-Hadamard / Fourier-style analysis of log-probability structure.
- `cmi.py`, `klComp.py`, `toricPlots.py` - analysis helpers.

## Data generation

`dataGeneration/` contains a mix of Python, Julia, and C++ helpers. The upstream tree includes generators for periodic/open boundary loop data, toric-code variants, long-range models, and exact or sampling-based routines.

## Notes

- `logs/` is the main output location for training runs.
