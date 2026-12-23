# CSAG for speech emotion recognition

Code for *Interpretable speech emotion recognition through acoustic group decomposition with CSAG*.

CSAG groups frozen speech features by their associations with acoustic measurements. Three neural heads contribute to the class logits. A class-conditional stability loss compares the relative contributions across speakers within each emotion.

## Datasets

| Corpus | Recordings | Speakers | Download |
| --- | ---: | ---: | --- |
| EMO-DB | 535 | 10 | [Zenodo v1.3.0](https://zenodo.org/records/7447302) · [ZIP](https://zenodo.org/records/7447302/files/emodb.zip?download=1) |
| CASIA | 1,200 | 4 | [Hugging Face](https://huggingface.co/datasets/BillyLin/CASIA_speech_emotion_recognition) · [AI Studio](https://aistudio.baidu.com/datasetdetail/209512) |

[Data and model setup](DATASET_ACCESS.md) · [Training and evaluation](REPRODUCIBILITY.md) · [Split manifest](data_splits/protocol.csv)

## Main results

Three classifiers use seeds 13, 37 and 73. Each classifier is refitted on training and validation utterances for 250 epochs. Predictions use the arithmetic mean of the three probability vectors.

| Corpus | Test protocol | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| EMO-DB | Held-out speakers 15 and 16 | 96.85% | 96.74% | 96.69% | 96.64% |
| CASIA | Stratified utterances, shared speakers | 94.33% | 94.47% | 94.33% | 94.37% |

To calculate these four metrics from the two archived ensemble confusion matrices, run the following command with NumPy installed.

```bash
python scripts/evaluate.py --reference
```

This command reads aggregate counts only. The [full workflow](REPRODUCIBILITY.md) produces new predictions, per-member statistics, uncertainty intervals and acoustic comparisons.

## Code map

| Experiment | Entry points |
| --- | --- |
| Partitions and features | [File matching](scripts/prepare_data.py), [acoustic measurements](scripts/extract_acoustics.py), [pooled features](scripts/encode.py), [intermediate layers](scripts/extract_multilayer.py) |
| Main ensembles | [Refit](scripts/train.py), [group assignment and heads](src/csag/ablation.py), [stability objective](src/csag/model.py), [evaluation](scripts/evaluate.py) |
| Ablations | [Pooled controls](scripts/final_deep_eval.py), [round 1](scripts/run_ablation.py), [round 2](scripts/run_ablation_round2.py), [measured controls](scripts/measured.py) |
| Interpretation | [Member-level contributions](analysis/group_contributions.py), [36 emotion pairs](analysis/emotion_pairs.py) |
| Model selection | [Budget](scripts/val_driven_budget.py), [layers](scripts/val_driven_layers.py), [inner selection](scripts/nested_selection.py) |

Raw audio and pretrained weights are obtained separately under the terms of their respective providers.
