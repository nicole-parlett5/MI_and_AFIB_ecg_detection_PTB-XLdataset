# Multi-label 12-lead ECG classifier on PTB-XL

Given a 10-second, 12-lead ECG at 100 Hz, the model outputs independent probabilities for the
5 diagnostic superclasses (NORM, MI, STTC, CD, HYP) and the 12 rhythm classes. Several labels
can be true at once: sigmoid outputs, `BCEWithLogitsLoss`.

The setup follows the PTB-XL benchmark of Strodthoff et al. (see [Credits](#credits)):
- raw 100 Hz signals, no filtering;
- per-lead standardization fit on the training folds;
- the official `strat_fold` split: folds 1–8 train, fold 9 validation, fold 10 test;
- xresnet1d / inception1d models trained on 2.5 s random crops and evaluated with a
  max over sliding windows;
- macro ROC AUC as the primary metric and Fmax as the secondary.

Research code. Not a medical device.

## Setup

Requires **Python 3.15.2** (the version used for the reported results). Package versions are
pinned in `requirements.txt`.

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
PATH="$PWD/.venv/bin:$PATH" ./scripts/download.sh  # PTB-XL 1.0.3, records100 only -> data/ptb-xl/ (~600 MB)
```

## Usage

```bash
python -m src.explore                                            # label counts, example plots
python -m src.train --config configs/super_rhythm_xresnet1d101.yaml  # [--epochs N] [--subset 0.05]
python -m src.evaluate --run runs/<run>                          # fold 9: model selection
python -m src.evaluate --run runs/<run> --split test --n-bootstrap 1000   # fold 10: once, at the end
python -m src.predict  --run runs/<run> path/to/record [more.npy ...]     # WFDB or (T, 12) .npy
```

| Path | Contents |
|---|---|
| `src/data.py` | Label building, split, patient-overlap check, per-lead scaler |
| `src/models.py` | xresnet1d50, xresnet1d101, inception1d |
| `src/train.py` | Training: OneCycle, max-over-windows validation, best checkpoint by fold 9 AUC, per-class thresholds fit on fold 9 |
| `src/evaluate.py` | Macro AUC, Fmax, per-class sensitivity / specificity / F1, bootstrap CIs |
| `src/predict.py` | Inference on new records; 500 Hz input is resampled to 100 Hz |
| `configs/` | One config per task / model |
| `runs/<run>/` | Run outputs: checkpoints, `train.log`, `thresholds.json`, metrics, predictions |

## Results

Run `runs/super_rhythm_xresnet1d101_e50`: one xresnet1d101 trained jointly on superclasses and
rhythm (17 outputs), 50 epochs. The checkpoint was chosen on fold 9 (epoch 34) and evaluated
once on fold 10, with 95% CIs from 1,000 bootstrap resamples.

| Fold 10 | Macro AUC (95% CI) | Strodthoff et al., xresnet1d101 |
|---|---|---|
| Superdiagnostic (5) | 0.930 (0.923–0.937) | 0.928 |
| Rhythm (12) | 0.961 (0.949–0.971) | 0.957 |

Both are within the CI of the published numbers: a match, not an improvement. The paper
trained a separate model for each task. Rare rhythm classes (AFLT, BIGU, PSVT, SVTAC, TRIGU) have
fewer than 10 test positives, so their per-class results are unreliable.

## Reproduce

Run these commands in order from the project root. Commands after step 1 assume the venv is
active (`source .venv/bin/activate`).

```bash
# 1. Environment and data (Python 3.15.2)
python3.15 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download.sh

# 2. Train: one xresnet1d101 on superclasses + rhythm (17 outputs), 50 epochs, seed 42.
#    Writes runs/super_rhythm_xresnet1d101_e50/: best.pt (best fold 9 AUC), last.pt,
#    train.log, history.json, and thresholds.json (per-class, max F1 on fold 9).
python -m src.train --config configs/super_rhythm_xresnet1d101.yaml --run-name super_rhythm_xresnet1d101_e50

# 3. Model selection on fold 9 only: compare the two checkpoints.
python -m src.evaluate --run runs/super_rhythm_xresnet1d101_e50 --checkpoint best.pt
python -m src.evaluate --run runs/super_rhythm_xresnet1d101_e50 --checkpoint last.pt
#    best.pt (epoch 34) was better on superdiagnostic, MI and rhythm AUC, so it was chosen.

# 4. Final evaluation on fold 10, run once.
python -m src.evaluate --run runs/super_rhythm_xresnet1d101_e50 --split test --checkpoint best.pt --n-bootstrap 1000

# 5. Predict on individual records (the 5 fold-10 examples used for the write-up).
python -m src.predict --run runs/super_rhythm_xresnet1d101_e50 \
    data/ptb-xl/records100/00000/00723_lr data/ptb-xl/records100/01000/01275_lr \
    data/ptb-xl/records100/00000/00569_lr data/ptb-xl/records100/02000/02324_lr \
    data/ptb-xl/records100/00000/00611_lr
```

Before training, `src/data.py` checks that no patient appears in more than one split. For this
task the training, validation and test folds should contain 17,417, 2,182 and 2,198 records.

**Hardware and timing.** The reported run used an Apple Silicon Mac with the GPU via PyTorch's
MPS backend. CUDA is used automatically if available; CPU works but is much slower.

| Step | Time |
|---|---|
| One epoch (training + fold 9 validation) | ~4 min (median 233 s) |
| Full 50-epoch training | ~3.5 h uninterrupted (this run took 4.6 h because 3 epochs stalled while the machine was busy or asleep) |
| Fold 10 evaluation with 1,000 bootstraps | ~2.5 min |
| First run only: building the signal cache in `data/cache/` | ~1 min |

**Seed and expected variation.** `seed: 42` (in the config) fixes the weight initialization, the
order of training records and the random crops. GPU kernels on MPS and CUDA are still not
deterministic, and results also depend on hardware and library versions, so a rerun will not
match bit for bit, and the best epoch may differ. Group macro AUCs should normally fall within
the 95% CIs reported above. Those CIs measure test-set sampling uncertainty, not run-to-run
training variation, so a rerun can occasionally land just outside them. Per-class results for
the rare rhythm classes vary the most.

The small outputs of the reported run (config, logs, thresholds, metrics, predictions) are in
`runs/super_rhythm_xresnet1d101_e50/`. Model weights are not stored in git; see
[Pretrained model](#pretrained-model).

## Pretrained model

The trained checkpoint `best.pt` (xresnet1d101, epoch 34, 135 MB) is available from this
repository's [GitHub Releases](../../releases). Everything else needed to use it (config, class
list, scaler, thresholds) is already in `runs/super_rhythm_xresnet1d101_e50/`.

1. Download `best.pt` from the latest release and place it at
   `runs/super_rhythm_xresnet1d101_e50/best.pt`.
2. Check the file (SHA-256):
   ```bash
   shasum -a 256 runs/super_rhythm_xresnet1d101_e50/best.pt
   # 8284e5467e4fac9ccecf263b0e3e07e2e46326b3d9962e340c250ca9928a1fc1
   ```
3. Run `predict.py` on a WFDB record or a `(1000, 12)` `.npy` at 100 Hz (in mV, leads in the
   order I, II, III, aVR, aVL, aVF, V1–V6). Use `--fs 500` for 500 Hz `.npy` input.
   ```bash
   python -m src.predict --run runs/super_rhythm_xresnet1d101_e50 path/to/record_or.npy
   ```
   For each input this prints the probability for every class and the labels above their
   thresholds, and writes `prediction.json` and a 12-lead plot to
   `runs/super_rhythm_xresnet1d101_e50/predictions/<name>/`.

The PTB-XL download is only needed to predict on PTB-XL records, not on your own files.

## License

The code is released under the [MIT License](LICENSE). To cite this project, see
[`CITATION.cff`](CITATION.cff).

Third-party licences:
- **PTB-XL data:** CC BY 4.0 (see [Credits](#credits)). It is not redistributed in this repository.
- **Benchmark code:** the reference implementation, `helme/ecg_ptbxl_benchmarking`, is GPL-3.0.
  This project does not include code from it.

## Credits

**Benchmark.** The task definitions, training recipe, evaluation protocol and model
architectures come from:

> Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021). Deep Learning for ECG Analysis:
> Benchmarks and Insights from PTB-XL. *IEEE Journal of Biomedical and Health Informatics*, 25(5),
> 1519–1528. https://doi.org/10.1109/JBHI.2020.3022989

The models in `src/models.py` are plain-PyTorch re-implementations modelled on the fastai-based
xresnet1d and inception1d in the authors' code,
[helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking) (GPL-3.0).

**Dataset.** PTB-XL v1.0.3, from PhysioNet, under the
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
license. The data is not modified or redistributed here: `scripts/download.sh` fetches the
original files, and resampling and standardization happen only in memory.

> Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large
> publicly available electrocardiography dataset (version 1.0.3). *PhysioNet*.
> https://doi.org/10.13026/kfzx-aw45

> Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., &
> Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset.
> *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6

**PhysioNet** (standard citation requested by PhysioNet):

> Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G.,
> & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*,
> 1(8), 792–795. https://doi.org/10.1038/s44360-026-00096-z
