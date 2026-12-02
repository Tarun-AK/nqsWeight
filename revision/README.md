# Numerics added in the revision

Code for the numerical results added in the revised version of "Unlearnable phases of matter":
the surface-code sweeps and diagnostics of Appendix B, the retraining of Figs. 5-7 with 20 seeds,
and the scripts that draw the figures.

The scripts expect the repository layout, with the datasets extracted at the repository root
(`traindata/<name>/...`, `testdata/<name>/...`) and the figure data in `revision/data/`.
Both are archived at https://doi.org/10.5281/zenodo.24761646. Set `NQS_ROOT` to the repository root
(`export NQS_ROOT=$PWD` from there), which the scripts in `opt/` use to find the models and the data.

## Requirements

Python 3.11 with JAX, Flax, Optax, NetKet, NumPy, SciPy, pandas and matplotlib. All runs use
double precision. Training was done on GPUs. The plotting scripts run on a laptop.

## Training and evaluation (`opt/`)

| File | Purpose |
|---|---|
| `train.py` | Trains the residual CNN on the surface-code ensembles (`toricopenpquv3` without a fixed logical sector, `toricopenpqv3` with it) for a list of error rates and seeds. Options select the system size, depth, optimizer, batch size, dataset size and loss. Uses `multiTrainer.py` and `models/resnet.py` from the repository root. |
| `resnet_sparse.py` | Faster implementation of the convolutions of `models/resnet.py`, with identical parameters. |
| `tn_fixed.py` | Exact probabilities of the fixed-sector ensemble by tensor-network contraction, and the logical flip. |
| `eval100k.py` | KL divergence of saved checkpoints on all 100,000 test samples, at the final training step. |
| `cmi_surface.py`, `cmi_check.py` | Exact conditional mutual information of the surface-code ensemble, and its checks on small lattices. |
| `lsq_snr.py` | Signal-to-noise ratio of the training gradient for distinguishing the logical sector. |
| `calib_noise.py` | Scale of the minibatch gradient noise, used to set the injected noise for SGD. |
| `make_train_ps.py`, `merge_states.py` | Helpers for the loss-function tests and the transfer chain. |
| `test_q.py` | Checks of the sampling and gradient code on a lattice small enough to enumerate. |
| `retrain_old.py` | Retrains the networks of Figs. 5-7 (repetition code, dephased Ising chain, toric-code syndromes) with more seeds. `python retrain_old.py verify <target>` compares it with the original training driver. |
| `eval_retrained.py`, `parity_retrained.py` | Test-set KL and sample parity of the retrained networks. |
| `*.sbatch`, `submit_*.sh`, `make_eval_list.sh`, `cmi_node_tasks.txt` | The Slurm jobs as they were run. They contain cluster-specific paths and assume the contents of `opt/` sit in `<repository>/opt/`. |

Example, a depth sweep at L = 10 without a fixed logical sector:

```
python opt/train.py --ds toricopenpquv3 --L 10 --layers 5 --dh 24 --dropout 0.4 \
    --seeds 15 --steps 400000 --out runs/pquv3_L10_l5
```

`--layers` is the number of residual blocks. The paper counts convolutional layers, 2 x blocks + 2.

## Figures

| File | Figures |
|---|---|
| `recover_fig3.py` ... `recover_fig7.py` | Re-evaluate the saved original runs behind Figs. 3-7 on the test sets. |
| `plot_fig3.py` | Fig. 3 |
| `plot_slides.py` | Fig. 4 (top) and the figures of Appendix B |
| `plot_fig4b.py` | Fig. 4 (bottom) |
| `plot_retrained.py` | Figs. 5-7 |
| `plot_collapse_alpha.py`, `robust_pc_windows.py` | Data collapse. Run with `RAW_LAYERS=1` to use the number of convolutional layers as the depth variable, as in the paper. |
| `robust_se.py` | Median over seeds and its standard error from the median absolute deviation, used by every figure. |

The plotting scripts read a matplotlib style file from `~/plotStyle.mplstyle`. Remove that line to use the default style.
