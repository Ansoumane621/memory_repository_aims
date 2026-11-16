# Data augmentation for multilingual health fact verification (AfrIFact-Health)

Controlled comparison of three data-augmentation methods — **EASE**, **ALP** and **NLLB-200 back-translation** — for the verification step of an agentic health-misinformation verification system covering 11 African languages.

Author: Ansoumane Condé — Master's thesis, AIMS Senegal.

## Protocol

- **Data:** AfrIFact-Health, 842 claims (89 source documents) in 11 languages (amharic, english, hausa, igbo, oromo, shona, swahili, twi, wolof, yoruba, zulu); single 80/20 split disjoint by document (671 train / 171 test claims, 71 / 18 documents), checked against a manifest of row identifiers and SHA-256 hashes.
- **Task:** (claim, evidence) → `supports` / `refutes` / `Not_Enough_Information`; 7,381 training pairs and 1,881 test pairs.
- **Classifier:** `BAAI/bge-reranker-v2-m3` fine-tuned with a 3-class head (2 epochs, lr 2e-5, effective batch 8, max length 256, seed 42).
- **Augmentation budget:** +100% of the training rows in each of the 11 languages, applied to the training set only.
- **Evaluation:** baseline (original train) vs. method (original + augmented train) in the same notebook, each evaluated once on the 20% test set; 95% CI of the Macro-F1 difference by document-level bootstrap.

## Results (20% test set)

| Method | Added pairs | Macro-F1 baseline | Macro-F1 method | Δ (points) | 95% CI | |
|---|---|---|---|---|---|---|
| EASE | 7,381 (+100.0%) | 0.840 | 0.814 | −2.6 | [−5.3; −0.4] | significant loss |
| ALP | 7,365 (+99.8%) | 0.835 | 0.842 | +0.7 | [−1.5; +2.8] | not significant |
| NLLB back-translation | 6,378 (+86.4%) | 0.823 | 0.826 | +0.3 | [−1.6; +1.9] | not significant |

## Repository structure

```
notebooks/   executed Kaggle notebooks (.ipynb, with outputs)
scripts/     Python exports of the same notebooks; each cell's output is kept as a comment block
scripts/figures/   figures produced by the notebooks
```

| File | Method |
|---|---|
| `01_EASE_80_20` | EASE (Rahman, Yin & Wang, 2023): evidence split into sentences, labels re-acquired with a multilingual NLI model |
| `02_ALP_80_20` | ALP (Kim et al., 2022): subtree exchange (Stanza parser) + WordNet synonyms; 10 languages via NLLB-200 translation |
| `03_NLLB_backtranslation_80_20` | Round-trip translation with `facebook/nllb-200-distilled-600M`, chrF filter [30, 97] |

## Running

The notebooks were run on Kaggle (Tesla T4 GPU, Internet on). Attach a dataset containing `dataset_train_80.csv`, `dataset_test_20.csv` and `manifest_split_80_20.json` (produced by the EDA/split notebook of the thesis), then *Run All*. The corpus files are not redistributed in this repository.
