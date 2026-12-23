# Reproduction guide

Run commands from the repository root. The recorded environment used an Apple M1 Pro, Python 3.13 for model code and Python 3.12 for Praat. The pooled encoders used PyTorch MPS and float16. The intermediate Whisper layers and the classifiers used CPU float32. Different hardware and library versions may change numerical results.

## 1. Environments

```bash
python3.13 -m venv .venv
python3.12 -m venv .venv-f0
.venv-f0/bin/python -m pip install -r requirements-acoustic.txt
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Inputs

Follow the [download instructions](DATASET_ACCESS.md). Local outputs go to `work/` by default. The optional environment variable `CSAG_WORK` selects another working directory. Use a fresh directory when changing hardware or inputs.

```bash
export CSAG_WORK="$PWD/work"
python scripts/prepare_data.py --emodb data/emodb --casia data/casia --whisper models/whisper --xlsr models/xlsr
.venv-f0/bin/python scripts/extract_acoustics.py --work "$CSAG_WORK/manifests/acoustic.csv" --out "$CSAG_WORK/cache/acoustic/praat/concepts.jsonl" --workers 4
```

## 3. Frozen features

```bash
python scripts/encode.py whisper
python scripts/encode.py second_model
python scripts/extract_multilayer.py casia
python scripts/features.py emodb --pooled
python scripts/features.py casia --pooled
```

The last-layer paths use mean and population SD pooling and 128 training-fitted PCA dimensions per encoder. The EMO-DB ensemble uses both branches. CASIA uses the concatenated means and sample SDs of Whisper layers 4, 8, 16 and 24 before final layer normalization. The CASIA pooled features support the controls. CPU-only users can pass `--device cpu` to both calls to `encode.py` for an alternative float32 run.

## 4. Fixed validation-directed refits

```bash
python scripts/train.py emodb
python scripts/train.py casia
python scripts/evaluate.py
python analysis/emotion_pairs.py
python analysis/group_contributions.py
```

The [fixed choices](configs/refit.json) are independent of the evaluation output. EMO-DB uses 304/104/127 utterances. CASIA uses 600/300/300 with all four speakers in each partition. The CASIA speaker normalization uses non-test recordings. Alignment, acoustic association and reference estimates use the training mask. Each neural head uses 16 hidden units, dropout 0.30 and feature noise with SD 0.05. The stability coefficient reaches 0.05 at epoch 30.

- `work/results/recognition_*.json` contains per-seed scores, sample SD, ensemble counts and 95% percentile intervals from 2,000 resamples within speaker–class cells. The observed speakers and fitted members stay fixed.
- `work/results/pairs/` contains directional errors for 21 EMO-DB and 15 CASIA pairs and within-speaker comparisons for 20 descriptors. Duration is stored in seconds.
- `work/results/margins_*.csv` gives signed winner-versus-runner-up terms for each fitted member. Probability averaging is a separate ensemble operation.

## 5. Optional controls and diagnostics

```bash
for corpus in emodb casia
do
  python scripts/final_deep_eval.py "$corpus"
  python scripts/measured.py "$corpus"
  python scripts/measured.py "$corpus" --fusion
  python scripts/nested_selection.py "$corpus"
done
python scripts/run_ablation.py
python scripts/run_ablation_round2.py
python scripts/val_driven_layers.py
python scripts/val_driven_budget.py emodb 50,75,100,150,200,250,350,500 D2
python scripts/val_driven_budget.py casia 174,250,350,500 4,8,16,24
python scripts/train.py casia --six-layer
python scripts/extract_multilayer.py emodb
python scripts/speaker_cv_select.py
```

The five-group acoustic controls use disjoint speakers for both corpora and a final stability coefficient of 0.20 when active. The matched pooled controls fit on training data and select checkpoints by validation. The six-layer diagnostic has its own output filename. Historical test-informed runs and transductive adaptation are separate analyses. Their scores do not enter the main-results table.
