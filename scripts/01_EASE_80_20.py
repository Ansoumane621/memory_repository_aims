# -*- coding: utf-8 -*-
"""
01 — EASE data augmentation (80/20 split)

Python export of the executed Kaggle notebook (01_EASE_80_20.ipynb).
Markdown cells are kept as comments; the output of each code cell is reproduced
as a comment block right after the cell. Figures are saved in figures/.
"""


# %% [markdown]
# # 01 — EASE data augmentation (80/20 split)
#
# **Author:** Ansoumane Condé — Master's thesis, AIMS Senegal
#
#
# **EASE** (*Extract Units, Acquire labels, Sift, Employ* — Rahman, Yin & Wang, ICNLSP 2023): training texts are split into smaller units, each unit is **re-labelled** by an independent pre-trained classifier (never a copy of the parent label), units can be filtered, and they are added to the training set.
#
# **Adaptation to our task** (claim/evidence pairs, 11 languages):
# - *Extract units:* the claim is kept and **the evidence is split into sentences**, giving (claim, evidence sentence) sub-pairs. Single-sentence evidences are not split. This is done for the 11 languages.
# - *Acquire labels:* pre-trained multilingual NLI model **`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`** (entailment → `supports`, contradiction → `refutes`, neutral → `Not_Enough_Information`). As XNLI does not cover the African languages of the corpus, each sub-pair is **translated into English with NLLB-200** only to obtain its label; the text added to the training set stays in its original language. The label order of the NLI model is read from its configuration.
# - *Sift:* the budget is fixed at **+100% of the train in each language**: 671 units are drawn at random (seed 42) from the units of each language, so the augmented train is exactly twice the original one (+7,381 pairs). Every language has more units than needed (from 910 in English to 1,842 in Hausa). The selection is random, so it is done before label acquisition (the labels of the units that are not selected are not needed).
# - *Employ:* added to the **80% train set only**.
#
#
# ### Protocol shared by the three method notebooks (EASE, ALP, NLLB)
# 1. **Data:** the single **80% train / 20% test** split produced by `00_EDA_split_80_20` (disjoint by document), checked against its manifest before running.
# 2. **Augmentation:** applied to the **80% train set only**; the 20% test set is never modified (fingerprint checked at the end).
# 3. **All 11 languages** (amharic, english, hausa, igbo, oromo, shona, swahili, twi, wolof, yoruba, zulu) are used everywhere: train and test pairs, augmentation (new examples in every language) and evaluation (Macro-F1 per language).
# 4. **Evaluation:** the **same** veracity classifier (claim, evidence) → 3 classes (`BAAI/bge-reranker-v2-m3` fine-tuned, same hyperparameters, same seed) is trained twice: **baseline** (original train) and **method** (original + augmented train). Both are evaluated **once** on the 20% test set: accuracy, Macro-F1, per-class F1, Macro-F1 per language, and a 95% confidence interval of the gain obtained by **document-level** bootstrap.
# 5. **One method per notebook.**
#
# **Running:** Kaggle, **GPU T4** (or P100) accelerator, **Internet on** (Hugging Face models), split dataset attached, then *Save Version → Save & Run All*.


# %% [markdown]
# ## 1. Configuration and environment


# %%
import os, sys, json, time, random, hashlib, glob, platform, datetime, importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

SEED = 42
LANGUAGES = ['amharic', 'english', 'hausa', 'igbo', 'oromo', 'shona',
             'swahili', 'twi', 'wolof', 'yoruba', 'zulu']
LABELS = {'Not_Enough_Information': 0, 'refutes': 1, 'supports': 2}
ID2LABEL = {v: k for k, v in LABELS.items()}
CLASS_NAMES = [ID2LABEL[i] for i in range(3)]

# Veracity classifier (claim, evidence) -> 3 classes, shared by the EASE, ALP and NLLB notebooks
CLASSIFIER = 'BAAI/bge-reranker-v2-m3'
HP = {
    'epochs': 2,
    'batch_size': 4,
    'grad_accumulation': 2,     # effective batch size 8
    'lr': 2e-5,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'max_length': 256,
}

METHOD = 'EASE'
OUTPUT_DIR = (f'/kaggle/working/results_{METHOD}' if os.path.isdir('/kaggle/working')
              else f'results_{METHOD}')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


set_seed()
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110


def _version(name):
    try:
        return importlib.import_module(name).__version__
    except Exception:
        return 'n/a'


ENV_INFO = {
    'run_date_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'python': sys.version.split()[0],
    'platform': platform.platform(),
    **{m: _version(m) for m in ['torch', 'transformers', 'sentence_transformers',
                                'sklearn', 'pandas', 'numpy']},
}
try:
    import torch
    ENV_INFO['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)'
except ImportError:
    ENV_INFO['gpu'] = 'torch not installed'
print(json.dumps(ENV_INFO, indent=2))
print(f'\nMethod: {METHOD} | outputs: {OUTPUT_DIR}')
print(f'Classifier: {CLASSIFIER} | hyperparameters: {HP}')

# ----- output -----
# {
#   "run_date_utc": "2026-11-16T15:07:01+00:00",
#   "python": "3.13.16",
#   "platform": "Linux-6.18.55+-x86_64-with-glibc2.39",
#   "torch": "2.11.0+cu130",
#   "transformers": "5.20.2",
#   "sentence_transformers": "5.7.0",
#   "sklearn": "1.6.1",
#   "pandas": "2.3.3",
#   "numpy": "2.1.3",
#   "gpu": "Tesla T4"
# }
#
# Method: EASE | outputs: /kaggle/working/results_EASE
# Classifier: BAAI/bge-reranker-v2-m3 | hyperparameters: {'epochs': 2, 'batch_size': 4, 'grad_accumulation': 2, 'lr': 2e-05, 'weight_decay': 0.01, 'warmup_ratio': 0.1, 'max_length': 256}


# %% [markdown]
# ## 2. Loading and checking the 80/20 split


# %%
def find_file(name):
    """Look for `name` in the attached Kaggle datasets, then in the working directory."""
    for root in ['/kaggle/input', '/kaggle/working', '.']:
        if os.path.isdir(root):
            hits = sorted(glob.glob(os.path.join(root, '**', name), recursive=True))
            if hits:
                return hits[0]
    raise FileNotFoundError(
        f"'{name}' not found. Attach the dataset produced by 00_EDA_split_80_20 "
        "(dataset_train_80.csv, dataset_test_20.csv, manifest_split_80_20.json).")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


TRAIN_PATH = find_file('dataset_train_80.csv')
TEST_PATH = find_file('dataset_test_20.csv')
MANIFEST_PATH = find_file('manifest_split_80_20.json')

df_train = pd.read_csv(TRAIN_PATH, encoding='utf-8')
df_test = pd.read_csv(TEST_PATH, encoding='utf-8')
with open(MANIFEST_PATH, encoding='utf-8') as f:
    MANIFEST = json.load(f)

print(f'Train: {TRAIN_PATH} -> {len(df_train)} rows, {df_train.instance_id.nunique()} documents')
print(f'Test:  {TEST_PATH} -> {len(df_test)} rows, {df_test.instance_id.nunique()} documents')

# The split must be exactly the one produced by 00_EDA_split_80_20
assert sorted(df_train['id']) == sorted(MANIFEST['train_ids']), 'Train set does not match the split manifest.'
assert sorted(df_test['id']) == sorted(MANIFEST['test_ids']), 'Test set does not match the split manifest.'
assert set(df_train.instance_id).isdisjoint(set(df_test.instance_id)), 'Leakage: document shared by train and test.'
print('Train SHA-256 matches manifest:', sha256_file(TRAIN_PATH) == MANIFEST['sha256']['dataset_train_80.csv'])
print('Test SHA-256 matches manifest: ', sha256_file(TEST_PATH) == MANIFEST['sha256']['dataset_test_20.csv'])
_test_share = len(df_test) / (len(df_train) + len(df_test))
print(f'Split checked: {len(df_train)} train / {len(df_test)} test rows '
      f'({1 - _test_share:.1%} / {_test_share:.1%}; '
      f'{MANIFEST["n_train_documents"]} / {MANIFEST["n_test_documents"]} documents), no shared document.')

# Fingerprint of the test set, checked again at the end of the notebook
TEST_FINGERPRINT = pd.util.hash_pandas_object(df_test, index=True).sum()
display(pd.DataFrame({'train': df_train['class'].value_counts(), 'test': df_test['class'].value_counts()}))

# ----- output -----
# Train: /kaggle/input/datasets/ansoumanecondeaims/memoire-data/dataset_train_80.csv -> 671 rows, 71 documents
# Test:  /kaggle/input/datasets/ansoumanecondeaims/memoire-data/dataset_test_20.csv -> 171 rows, 18 documents
# Train SHA-256 matches manifest: True
# Test SHA-256 matches manifest:  True
# Split checked: 671 train / 171 test rows (79.7% / 20.3%; 71 / 18 documents), no shared document.
#                         train  test
# class                              
# Not_Enough_Information    218    57
# refutes                   226    57
# supports                  227    57


# %% [markdown]
# ## 3. (claim, evidence) pairs for train and test, 11 languages


# %%
def build_pairs(df, languages=LANGUAGES):
    """One (claim, evidence) pair per row and per language, labelled with the row class."""
    rows = []
    for lang in languages:
        for _, r in df.iterrows():
            rows.append({'id': r['id'], 'instance_id': r['instance_id'], 'language': lang,
                         'claim': str(r[f'{lang}_claim']), 'evidence': str(r[f'{lang}_evidence']),
                         'label': LABELS[r['class']], 'origin': 'original'})
    return pd.DataFrame(rows)


train_pairs = build_pairs(df_train)
test_pairs = build_pairs(df_test)
print(f'Train pairs (original): {len(train_pairs)} = {len(df_train)} rows x {len(LANGUAGES)} languages')
print(f'Test pairs:             {len(test_pairs)} = {len(df_test)} rows x {len(LANGUAGES)} languages (never augmented)')
display(test_pairs.groupby('language').size().rename('test pairs').to_frame().T)

# ----- output -----
# Train pairs (original): 7381 = 671 rows x 11 languages
# Test pairs:             1881 = 171 rows x 11 languages (never augmented)
# language    amharic  english  hausa  igbo  oromo  shona  swahili  twi  wolof  \
# test pairs      171      171    171   171    171    171      171  171    171   
#
# language    yoruba  zulu  
# test pairs     171   171  


# %% [markdown]
# ## 4. EASE step 1 — *Extract units* (evidence sentences of the train set, 11 languages)


# %%
import re

EASE_TARGET = 1.00       # +100% of the train rows in each language (671 units per language)
NLI_MODEL = 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'
NLLB_MODEL = 'facebook/nllb-200-distilled-600M'
NLLB_CODES = {'amharic': 'amh_Ethi', 'english': 'eng_Latn', 'hausa': 'hau_Latn', 'igbo': 'ibo_Latn',
              'oromo': 'gaz_Latn', 'shona': 'sna_Latn', 'swahili': 'swh_Latn', 'twi': 'twi_Latn',
              'wolof': 'wol_Latn', 'yoruba': 'yor_Latn', 'zulu': 'zul_Latn'}

SENTENCE_END = re.compile(r'(?<=[\.\!\?…።])\s+')   # strong punctuation, including the Ethiopic full stop


def split_units(text, min_words=4):
    """Split into sentences; fragments that are too short are merged with the next one."""
    parts = [p.strip() for p in SENTENCE_END.split(str(text).strip()) if p.strip()]
    if len(parts) <= 1:
        return parts
    units, buffer = [], ''
    for part in parts:
        buffer = f'{buffer} {part}'.strip() if buffer else part
        if len(buffer.split()) >= min_words:
            units.append(buffer)
            buffer = ''
    if buffer:
        if units:
            units[-1] = f'{units[-1]} {buffer}'.strip()
        else:
            units.append(buffer)
    return units


assert split_units('Only one sentence here.') == ['Only one sentence here.']
assert len(split_units('The ministry confirmed the case. No community transmission was reported.')) == 2

units = []
for lang in LANGUAGES:
    for _, r in df_train.iterrows():
        pieces = split_units(r[f'{lang}_evidence'])
        if len(pieces) <= 1:
            continue
        for i, u in enumerate(pieces):
            units.append({'source_id': r['id'], 'instance_id': r['instance_id'], 'language': lang,
                          'claim': r[f'{lang}_claim'], 'evidence_unit': u, 'unit_index': i,
                          'n_units': len(pieces), 'parent_label': r['class']})
df_all_units = pd.DataFrame(units)
print(f'{len(df_all_units)} units extracted from {df_all_units.source_id.nunique()} train rows (out of {len(df_train)}).')

# ----- output -----
# 18131 units extracted from 629 train rows (out of 671).


# %% [markdown]
# ## 5. EASE step 2 — *Sift* (budget: +100% of the train in each language)


# %%
N_PER_LANGUAGE = round(len(df_train) * EASE_TARGET)
selected = []
for lang in LANGUAGES:
    pool = df_all_units[df_all_units.language == lang]
    n = min(N_PER_LANGUAGE, len(pool))
    selected.append(pool.sample(n=n, random_state=SEED))
df_units = pd.concat(selected).sort_index().reset_index(drop=True)
sift_table = pd.DataFrame({'available_units': df_all_units.groupby('language').size(),
                           'selected_units': df_units.groupby('language').size()}).reindex(LANGUAGES)
sift_table['target'] = N_PER_LANGUAGE
print(f'Sift: {len(df_units)} units selected ({N_PER_LANGUAGE} per language = +{EASE_TARGET:.0%} of the train rows).')
display(sift_table)

# ----- output -----
# Sift: 7381 units selected (671 per language = +100% of the train rows).
#           available_units  selected_units  target
# language                                         
# amharic              1242             671     671
# english               910             671     671
# hausa                1842             671     671
# igbo                 1808             671     671
# oromo                1780             671     671
# shona                1568             671     671
# swahili              1824             671     671
# twi                  1804             671     671
# wolof                1752             671     671
# yoruba               1801             671     671
# zulu                 1800             671     671


# %% [markdown]
# ## 6. EASE step 3 — *Acquire labels* (translation into English + pre-trained NLI)


# %%
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
nllb_tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(_dev).eval()
nllb_model.generation_config.max_length = None   # length is set by max_new_tokens in generate()


@torch.no_grad()
def translate_to_english(texts, lang, batch_size=16, max_len=200):
    if lang == 'english':
        return list(texts)
    nllb_tok.src_lang = NLLB_CODES[lang]
    out = []
    for i in range(0, len(texts), batch_size):
        enc = nllb_tok(texts[i:i + batch_size], return_tensors='pt', padding=True, truncation=True,
                       max_length=max_len).to(_dev)
        gen = nllb_model.generate(**enc, forced_bos_token_id=nllb_tok.convert_tokens_to_ids('eng_Latn'),
                                  max_new_tokens=max_len, num_beams=2)
        out.extend(nllb_tok.batch_decode(gen, skip_special_tokens=True))
    return out


def free_memory():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_t0 = time.time()
df_units['claim_en'] = ''
df_units['evidence_unit_en'] = ''
for lang, group in df_units.groupby('language'):
    unique_claims = group['claim'].unique().tolist()      # each claim is translated once
    claim_map = dict(zip(unique_claims, translate_to_english(unique_claims, lang)))
    df_units.loc[group.index, 'claim_en'] = group['claim'].map(claim_map)
    df_units.loc[group.index, 'evidence_unit_en'] = translate_to_english(group['evidence_unit'].tolist(), lang)
    print(f'  {lang:8s}: {len(group)} units translated ({time.time() - _t0:.0f}s)')
del nllb_model
free_memory()
display(df_units[['language', 'claim', 'claim_en', 'evidence_unit_en']].sample(5, random_state=SEED))

# ----- output -----
# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
#   amharic : 671 units translated (192s)
#   english : 671 units translated (192s)
#   hausa   : 671 units translated (385s)
#   igbo    : 671 units translated (571s)
#   oromo   : 671 units translated (744s)
#   shona   : 671 units translated (926s)
#   swahili : 671 units translated (1108s)
#   twi     : 671 units translated (1298s)
#   wolof   : 671 units translated (1500s)
#   yoruba  : 671 units translated (1689s)
#   zulu    : 671 units translated (1868s)
#      language                                              claim  \
# 1103  english  Sexual health issues are diverse, covering sex...   
# 2338     igbo  Mgbanwe nke oge nwere ike imetụta mgbanwe nke ...   
# 7201     zulu  Amandla okuthiwa atholaka obisini lwebele ahla...   
# 4013    shona  Zvikonzero zvikuru zvinodzivirira vakadzi neva...   
# 2684    oromo  Hanqaaquun Taenia solium karaa faalama manca’a...   
#
#                                                claim_en  \
# 1103  Sexual health issues are diverse, covering sex...   
# 2338  Changes in weather can affect changes in certa...   
# 7201  The energy allegedly derived from breast milk ...   
# 4013  The main reasons that prevent women and girls ...   
# 2684  Tenia solium eggs can spread through contamina...   
#
#                                        evidence_unit_en  
# 1103  They also include negative consequences or con...  
# 2338  Chemical disasters caused by poisons include v...  
# 7201  Breast milk provides all the energy and nutrit...  
# 4013  As a result, women and girls face high risks o...  
# 2684  However, if the eggs or the rotten tape pass t...  


# %%
nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(_dev).eval()

# Label order read from the model configuration
nli_to_label = {}
for idx, name in nli_model.config.id2label.items():
    name = name.lower()
    if 'entail' in name:
        nli_to_label[int(idx)] = 'supports'
    elif 'contra' in name:
        nli_to_label[int(idx)] = 'refutes'
    elif 'neutral' in name:
        nli_to_label[int(idx)] = 'Not_Enough_Information'
assert sorted(nli_to_label.values()) == sorted(LABELS), f'Unexpected NLI labels: {nli_model.config.id2label}'
print('NLI label -> class:', {nli_model.config.id2label[k]: v for k, v in nli_to_label.items()})

acquired = []
with torch.no_grad():
    for i in range(0, len(df_units), 32):
        batch = df_units.iloc[i:i + 32]
        # NLI convention: premise = evidence, hypothesis = claim
        enc = nli_tok(batch['evidence_unit_en'].tolist(), batch['claim_en'].tolist(), return_tensors='pt',
                      padding=True, truncation=True, max_length=256).to(_dev)
        acquired.extend(nli_to_label[p] for p in nli_model(**enc).logits.argmax(-1).tolist())
del nli_model
free_memory()

df_units['acquired_label'] = acquired
agreement = (df_units['acquired_label'] == df_units['parent_label']).mean()
print(f'\n{len(df_units)} units re-labelled. Agreement with the parent label: {agreement:.1%} '
      '(below 100% by design: this is the principle of EASE).')
print('Parent label (rows) x acquired label (columns):')
display(pd.crosstab(df_units['parent_label'], df_units['acquired_label']))
print('Acquired labels per language:')
display(pd.crosstab(df_units['language'], df_units['acquired_label']).reindex(LANGUAGES))

# ----- output -----
# NLI label -> class: {'entailment': 'supports', 'neutral': 'Not_Enough_Information', 'contradiction': 'refutes'}
#
# 7381 units re-labelled. Agreement with the parent label: 47.8% (below 100% by design: this is the principle of EASE).
# Parent label (rows) x acquired label (columns):
# acquired_label          Not_Enough_Information  refutes  supports
# parent_label                                                     
# Not_Enough_Information                    2415       19         2
# refutes                                   1595      883        39
# supports                                  2008      193       227
# Acquired labels per language:
# acquired_label  Not_Enough_Information  refutes  supports
# language                                                 
# amharic                            530      113        28
# english                            523      116        32
# hausa                              563       94        14
# igbo                               548      102        21
# oromo                              551       87        33
# shona                              538      110        23
# swahili                            563       78        30
# twi                                539      107        25
# wolof                              553      106        12
# yoruba                             562       90        19
# zulu                               548       92        31


# %% [markdown]
# ## 7. EASE step 4 — *Employ* (80% train set only)


# %%
df_ease = df_units.copy()
if df_ease.empty:
    raise RuntimeError('No EASE unit kept.')

assert set(df_ease.instance_id).isdisjoint(set(df_test.instance_id)), 'Leakage: unit from a test document'
_test_evidences = set(pd.concat([df_test[f'{l}_evidence'] for l in LANGUAGES]))
assert not df_ease['evidence_unit'].isin(_test_evidences).any(), 'Leakage: unit identical to a test evidence'

augmented_pairs = pd.DataFrame({
    'id': df_ease['source_id'] + '_ease' + df_ease['unit_index'].astype(str),
    'instance_id': df_ease['instance_id'], 'language': df_ease['language'], 'claim': df_ease['claim'],
    'evidence': df_ease['evidence_unit'], 'label': df_ease['acquired_label'].map(LABELS), 'origin': 'ease'})
augmented_train_pairs = pd.concat([train_pairs, augmented_pairs], ignore_index=True)

AUGMENTATION_INFO = {
    'method': 'EASE', 'nli_model': NLI_MODEL, 'translation_model': NLLB_MODEL,
    'target_per_language': EASE_TARGET, 'n_units_available': int(len(df_all_units)),
    'n_units': int(len(df_ease)), 'parent_label_agreement': float(agreement),
    'units_per_language': df_ease['language'].value_counts().to_dict(),
    'acquired_labels': df_ease['acquired_label'].value_counts().to_dict(),
    'original_train_pairs': int(len(train_pairs)), 'augmented_train_pairs': int(len(augmented_train_pairs)),
}
df_ease.to_csv(os.path.join(OUTPUT_DIR, 'ease_relabelled_units.csv'), index=False)
print(f'Train: {len(train_pairs)} original pairs + {len(augmented_pairs)} EASE pairs = '
      f'{len(augmented_train_pairs)} (+{len(augmented_pairs) / len(train_pairs):.1%}). Test set unchanged.')

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
augmented_pairs.groupby('language').size().reindex(LANGUAGES).plot.bar(ax=axes[0], rot=35, color='#3b82f6')
axes[0].set_title('EASE pairs added per language')
pd.DataFrame({'original': train_pairs.label.map(ID2LABEL).value_counts(),
              'EASE added': augmented_pairs.label.map(ID2LABEL).value_counts()}).plot.bar(ax=axes[1], rot=0)
axes[1].set_title('Classes: original vs added pairs')
plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'ease_augmentation.png'), dpi=200); plt.show()

print('\nExamples of added units (one per language):')
for _, r in df_ease.groupby('language').head(1).iterrows():
    print(f'[{r.language} | parent={r.parent_label} -> acquired={r.acquired_label}]\n  claim: {r.claim}\n  unit:  {r.evidence_unit}\n')

# ----- output -----
# Train: 7381 original pairs + 7381 EASE pairs = 14762 (+100.0%). Test set unchanged.
# [figure saved: figures/01_EASE_80_20_fig01.png]
# Examples of added units (one per language):
# [amharic | parent=supports -> acquired=Not_Enough_Information]
#   claim: የዓለም ጤና ድርጅት እንደገለጸው የአእምሮ ሕመም ለአረጋውያን በተለይም በዝቅተኛ እና መካከለኛ ኢኮኖሚ አገሮች ውስጥ ለሚኖሩ በጣም አደገኛ ነው።
#   unit:  ማጠቃሊያ፡- የመርሳት በሽታ የአንድን ሰው የእለት ተእለት እንቅስቃሴን ለማስጠበቅ ባለው አቅም ላይ ከፍተኛ ድጋፍ የሚያደርጉ የማስታወስ ችሎታን፣ ሌሎች የግንዛቤ ችሎታዎችን እና ባህሪን ለሚጎዱ የበርካታ በሽታዎች ጃንጥላ ትርጉም ነው፡፡ ምንም እንኳን ዕድሜ ለአእምሮ ሕመም በጣም ጠንካራ የታወቀ አደጋ ቢሆንም፣ የእርጅና መደበኛ አካል አይደለም።
#
# [english | parent=refutes -> acquired=refutes]
#   claim: There is no need to protect human health from the negative results of poorly managed chemicals hence there is need for multi sectoral action for this
#   unit:  But other chemicals are highly hazardous and can negatively affect our health and environment when improperly managed.
#
# [hausa | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: A wasu yankunan, tsarin tantancewa na ba da gudunmawar jini ya haɗa gwaje-gwaje daban-daban na cututtuka daban-daban da za su iya yaduwa ta ƙarin jini.
#   unit:  Duka magungunan guda biyun masu kyau da tasiri ne 100% wajen warkar da cutar idan aka sha maganin jim kaɗan bayan kamuwa da ciwon, wanda ya haɗa da faruwar cutar wacce ake ɗauka yayin ɗaukar ciki da hauhuwa.
#
# [igbo | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: Na mpaghara ụfọdụ, usoro nnyocha maka inye onyinye ọbara gụnyere ọtụtụ nnwale maka ọrịa dị iche iche a na-ebufe site na mmịnye ọbara.
#   unit:  Ọgwụgwọ: Enwere ike iji ọgwụ abụọ na-egbochi amịmị gwọọ ọrịa Chagas: benznidazole nà nifurtimox.
#
# [oromo | parent=supports -> acquired=Not_Enough_Information]
#   claim: Hanqaaquun Taenia solium karaa faalama manca’aa nyaataa, bishaanii fi fuula irratti babal’atu, akkasumas yeroo namaan liqimfamu dhukkuba cysticercosis fiduu danda’a.
#   unit:  Haa ta’u malee, hanqaaquun raammoo teeppii manca’aa raammoo teeppii baattuu keessa kan darbu yoo ta’u, qulqullinni sirriitti yoo hin eegamne naannoo faaluu danda’a.
#
# [shona | parent=refutes -> acquired=Not_Enough_Information]
#   claim: WHO haina kuburitsa mazano ekutarisira njodzi dzinokonzerwa nemakemikari gumi anonyanya kukonzera dambudziko rehutano hweveruzhinji. Hakuna gwara rakasimbiswa rekuti chikamu chezvehutano chipinde mukurongwa kwenguva refu rinoenderana nekutarisirwa kwemakemikari epasi rose richitarisana nechinangwa cha2020 nekupfuura. Hakuna bhuku rebasa rakagadzirwa rinopa Nyika Nhengo nzira yakarongeka yekubatsira pakuronga zviitiko, kusarudza zvinokosheswa, uye kupfuura negwara iri
#   unit:  Kugadzirwa nekushandiswa kwemakemikari kunoramba kuchiwedzera pasi rose, kunyanya munyika dzichiri kusimukira.
#
# [swahili | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: Katika baadhi ya kanda, itifaki za uchunguzi wa michango ya damu ni pamoja na vipimo vingi kwa maambukizi yanayoenezwa kwa kuongezewa damu.
#   unit:  Dawa zote mbili zinafaa kwa karibu 100% katika kuponya ugonjwa ikiwa zitatolewa mara baada ya kuambukizwa, pamoja na kesi za maambukizi ya kuzaliwa.
#
# [twi | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: Wɔ mantam binom mu, nhwehwɛmu nhyehyɛeɛ ma mogya a wɔtwe kyɛ ɛde nhwehwɛmu ahodoɔ wɔ mogya no a wɔde ma na ɛde yareɛ sane obi ka ho.
#   unit:  Ayaresa: Wobɛtumi de nnuro mienu a ɛkum mmoawa a ɛde yareɛ ba no asa Kyagas yareɛ no: benznidazole ne nifurtimose.
#
# [wolof | parent=supports -> acquired=Not_Enough_Information]
#   claim: Nen yu Taenia solium yi dañuy tasaaroo ci ñam, ndox ak kaw suuf, te su leen nit ñi lekkee, mën nañu leen a jural jàngoroy jagadi reesal.
#   unit:  Waaye neni tenia dañuy jóge ci ki leen puub, su fekkee dëkkuwaay bi dafa dese baax, mën nañu wasaaroo ci jaww ji.
#
# [yoruba | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: Ní àwọn ẹkùn kan, àwọn ìgbésẹ̀ fún ìfẹ̀jẹ̀tọrẹ ní àwọn àyẹ̀wò olójúpúpọ̀ fún ọ̀pọ̀lọpọ̀ ààrùn tí ó ṣeé taari.
#   unit:  Ṣùgbọ́n ṣá, ìmúyányán àwọn méjéèjì máa ń dínkù bí ọjọ́ ìkó-àrùn náà bá ti pẹ́, àti pé àwọn ìmọ̀lára burúkú náà máa ń wá déédéé ní ọjọ́ ogbó.
#
# [zulu | parent=Not_Enough_Information -> acquired=Not_Enough_Information]
#   claim: Ezindaweni ezithile, izinqubo zokuhlola zokunikezwa kwegazi zifaka imithetho eminingi yokuhlola izifo ezithathelaniswa ngogazi.
#   unit:  Yomibili le mithi icishe isebenze ngempumelelo engu-100% ekwelapheni isifo uma inikezwa ngokushesha ngemva kokutheleleka ngesifo, kuhlanganise nezimo zokutheleleka ngesikhathi sokuzalwa.
#
# [previous line repeated 1 more times]


# %% [markdown]
# ## Training: baseline, then method (same classifier, same hyperparameters)


# %%
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
AMP = DEVICE.type == 'cuda'
print('Device:', DEVICE)


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_classifier(pairs, run_name):
    """Fine-tune the classifier on `pairs`. Same hyperparameters, seed and data order for the
    baseline and the augmented run: only the training data differ."""
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER)
    model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER, num_labels=3, id2label=ID2LABEL, label2id=LABELS,
        ignore_mismatched_sizes=True)  # the reranker head (1 output) is replaced by a 3-class head
    model.to(DEVICE)
    if AMP:
        model.gradient_checkpointing_enable()
    claims, evidences, labels = pairs['claim'].tolist(), pairs['evidence'].tolist(), pairs['label'].tolist()
    loader = DataLoader(list(range(len(pairs))), batch_size=HP['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    n_steps = (len(loader) // HP['grad_accumulation']) * HP['epochs']
    optimizer = torch.optim.AdamW(model.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay'])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(HP['warmup_ratio'] * n_steps), max(n_steps, 1))
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    history, start = [], time.time()
    model.train()
    for epoch in range(HP['epochs']):
        total_loss, n_batches = 0.0, 0
        for step, batch in enumerate(loader):
            batch = batch.tolist()
            enc = tokenizer([claims[i] for i in batch], [evidences[i] for i in batch], truncation=True,
                            max_length=HP['max_length'], padding=True, return_tensors='pt').to(DEVICE)
            y = torch.tensor([labels[i] for i in batch], device=DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
                loss = model(**enc, labels=y).loss / HP['grad_accumulation']
            scaler.scale(loss).backward()
            if (step + 1) % HP['grad_accumulation'] == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            total_loss += loss.item() * HP['grad_accumulation']
            n_batches += 1
        history.append({'epoch': epoch + 1, 'mean_loss': total_loss / max(n_batches, 1)})
        print(f'[{run_name}] epoch {epoch + 1}/{HP["epochs"]}: mean loss = {history[-1]["mean_loss"]:.4f} '
              f'({time.time() - start:.0f}s elapsed)')
    model.eval()
    duration = time.time() - start
    print(f'[{run_name}] training done: {len(pairs)} pairs, {duration:.0f}s.')
    return {'name': run_name, 'model': model, 'tokenizer': tokenizer, 'duration_s': duration,
            'n_train_pairs': len(pairs), 'history': history}


@torch.no_grad()
def predict(result, pairs, batch_size=32):
    model, tokenizer = result['model'], result['tokenizer']
    preds = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs.iloc[i:i + batch_size]
        enc = tokenizer(batch['claim'].tolist(), batch['evidence'].tolist(), truncation=True,
                        max_length=HP['max_length'], padding=True, return_tensors='pt').to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            logits = model(**enc).logits
        preds.extend(logits.argmax(dim=-1).tolist())
    return np.array(preds)


def train_and_predict_test(pairs, run_name):
    """Train, predict the 20% test set once, then free the GPU (one model in memory at a time)."""
    result = train_classifier(pairs, run_name)
    preds = predict(result, test_pairs)
    info = {k: result[k] for k in ['name', 'duration_s', 'n_train_pairs', 'history']}
    del result
    free_gpu()
    return preds, info

# ----- output -----
# Device: cuda:0


# %%
# Run 1: baseline (original 80% train)
preds_baseline, info_baseline = train_and_predict_test(train_pairs, 'baseline')

# ----- output -----
# [transformers] You passed `num_labels=3` which is incompatible to the `id2label` map of length `1`.
# [transformers] XLMRobertaForSequenceClassification LOAD REPORT from: BAAI/bge-reranker-v2-m3
# Key                        | Status   |                                                                                         
# ---------------------------+----------+-----------------------------------------------------------------------------------------
# classifier.out_proj.bias   | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1]) vs model:torch.Size([3])            
# classifier.out_proj.weight | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1, 1024]) vs model:torch.Size([3, 1024])
#
# Notes:
# - MISMATCH:	ckpt weights were loaded, but they did not match the original empty weight shapes.
# [transformers] `use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.
# [baseline] epoch 1/2: mean loss = 0.5414 (693s elapsed)
# [baseline] epoch 2/2: mean loss = 0.2767 (1384s elapsed)
# [baseline] training done: 7381 pairs, 1384s.


# %%
# Run 2: original 80% train + augmented examples
preds_method, info_method = train_and_predict_test(augmented_train_pairs, METHOD)

# ----- output -----
# [transformers] You passed `num_labels=3` which is incompatible to the `id2label` map of length `1`.
# [transformers] XLMRobertaForSequenceClassification LOAD REPORT from: BAAI/bge-reranker-v2-m3
# Key                        | Status   |                                                                                         
# ---------------------------+----------+-----------------------------------------------------------------------------------------
# classifier.out_proj.bias   | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1]) vs model:torch.Size([3])            
# classifier.out_proj.weight | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1, 1024]) vs model:torch.Size([3, 1024])
#
# Notes:
# - MISMATCH:	ckpt weights were loaded, but they did not match the original empty weight shapes.
# [EASE] epoch 1/2: mean loss = 0.5641 (1323s elapsed)
# [EASE] epoch 2/2: mean loss = 0.3403 (2642s elapsed)
# [EASE] training done: 14762 pairs, 2642s.


# %% [markdown]
# ## Results on the 20% test set


# %%
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

y_test = test_pairs['label'].to_numpy()


def metrics(preds):
    return {'accuracy': accuracy_score(y_test, preds),
            'macro_f1': f1_score(y_test, preds, average='macro'),
            **{f'f1_{ID2LABEL[c]}': f1_score(y_test, preds, labels=[c], average='macro') for c in range(3)}}


def show_report(preds, title):
    print(f'\n=== {title} -- 20% test set ({len(y_test)} pairs) ===')
    print(classification_report(y_test, preds, target_names=CLASS_NAMES, digits=3, zero_division=0))
    return confusion_matrix(y_test, preds, labels=[0, 1, 2])


def bootstrap_delta_by_document(preds_ref, preds_new, n_iter=2000, seed=SEED):
    """95% CI of the Macro-F1 difference (new - reference), resampling whole documents
    (the 11 languages and the claims of one document are not independent)."""
    rng = np.random.default_rng(seed)
    docs = test_pairs['instance_id'].to_numpy()
    unique_docs = np.unique(docs)
    idx_by_doc = {d: np.where(docs == d)[0] for d in unique_docs}
    deltas = []
    for _ in range(n_iter):
        sample = rng.choice(unique_docs, size=len(unique_docs), replace=True)
        idx = np.concatenate([idx_by_doc[d] for d in sample])
        deltas.append(f1_score(y_test[idx], preds_new[idx], average='macro')
                      - f1_score(y_test[idx], preds_ref[idx], average='macro'))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def compare(preds_baseline, preds_method, method_name):
    cm_b = show_report(preds_baseline, 'BASELINE (original train)')
    cm_m = show_report(preds_method, f'{method_name} (original + augmented train)')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, cm, title in zip(axes, [cm_b, cm_m], ['Baseline', method_name]):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_title(f'Confusion matrix -- {title} (20% test)')
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrices.png'), dpi=200)
    plt.show()

    m_b, m_m = metrics(preds_baseline), metrics(preds_method)
    table = pd.DataFrame([{'run': 'baseline', **m_b}, {'run': method_name, **m_m}]).set_index('run')
    print('\n=== Overall comparison (20% test) ===')
    display(table.round(4))

    ci_low, ci_high = bootstrap_delta_by_document(preds_baseline, preds_method)
    delta = m_m['macro_f1'] - m_b['macro_f1']
    significant = not (ci_low <= 0 <= ci_high)
    print(f'\nMacro-F1 difference ({method_name} - baseline): {delta:+.4f} '
          f'[95% CI by document: {ci_low:+.4f}; {ci_high:+.4f}] -> '
          f'{"SIGNIFICANT" if significant else "NOT significant"} at document level '
          f'({test_pairs.instance_id.nunique()} test documents).')

    per_lang = []
    for lang in LANGUAGES:
        mask = (test_pairs['language'] == lang).to_numpy()
        per_lang.append({'language': lang,
                         'macro_f1_baseline': f1_score(y_test[mask], preds_baseline[mask], average='macro'),
                         f'macro_f1_{method_name}': f1_score(y_test[mask], preds_method[mask], average='macro')})
    per_lang = pd.DataFrame(per_lang).set_index('language')
    per_lang['delta'] = per_lang[f'macro_f1_{method_name}'] - per_lang['macro_f1_baseline']
    print('\n=== Macro-F1 per language (20% test) ===')
    display(per_lang.round(4))

    ax = per_lang[['macro_f1_baseline', f'macro_f1_{method_name}']].plot.bar(figsize=(11, 4.5), rot=30)
    ax.set_ylabel('Macro-F1'); ax.set_ylim(0, 1)
    ax.set_title(f'Macro-F1 per language -- baseline vs {method_name} (20% test)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'macro_f1_per_language.png'), dpi=200)
    plt.show()

    return {'overall': table, 'per_language': per_lang, 'delta_macro_f1': delta,
            'ci95_delta': [ci_low, ci_high], 'significant': significant}


# %%
comparison = compare(preds_baseline, preds_method, 'EASE')

# ----- output -----
# === BASELINE (original train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.954     0.959     0.956       627
#                refutes      0.767     0.775     0.771       627
#               supports      0.801     0.788     0.794       627
#
#               accuracy                          0.841      1881
#              macro avg      0.840     0.841     0.840      1881
#           weighted avg      0.840     0.841     0.840      1881
#
# [previous line repeated 1 more times]
# === EASE (original + augmented train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.879     0.959     0.917       627
#                refutes      0.751     0.759     0.755       627
#               supports      0.815     0.732     0.771       627
#
#               accuracy                          0.817      1881
#              macro avg      0.815     0.817     0.814      1881
#           weighted avg      0.815     0.817     0.814      1881
#
# [previous line repeated 1 more times]
# [figure saved: figures/01_EASE_80_20_fig02.png]
# === Overall comparison (20% test) ===
#           accuracy  macro_f1  f1_Not_Enough_Information  f1_refutes  \
# run                                                                   
# baseline    0.8405    0.8404                     0.9562      0.7708   
# EASE        0.8166    0.8144                     0.9169      0.7550   
#
#           f1_supports  
# run                    
# baseline       0.7942  
# EASE           0.7714  
# Macro-F1 difference (EASE - baseline): -0.0260 [95% CI by document: -0.0533; -0.0038] -> SIGNIFICANT at document level (18 test documents).
#
# === Macro-F1 per language (20% test) ===
#           macro_f1_baseline  macro_f1_EASE   delta
# language                                          
# amharic              0.9129         0.8581 -0.0547
# english              0.9240         0.8874 -0.0367
# hausa                0.8657         0.8348 -0.0309
# igbo                 0.8592         0.8083 -0.0510
# oromo                0.8369         0.8403  0.0035
# shona                0.7881         0.7640 -0.0240
# swahili              0.8879         0.8622 -0.0258
# twi                  0.7726         0.7973  0.0246
# wolof                0.7971         0.7773 -0.0198
# yoruba               0.7591         0.7058 -0.0533
# zulu                 0.8400         0.8220 -0.0180
# [figure saved: figures/01_EASE_80_20_fig03.png]


# %% [markdown]
# ## Saving results and final checks


# %%
comparison['overall'].to_csv(os.path.join(OUTPUT_DIR, 'overall_results_test20.csv'))
comparison['per_language'].to_csv(os.path.join(OUTPUT_DIR, 'per_language_results_test20.csv'))
_pred = test_pairs[['id', 'instance_id', 'language', 'label']].copy()
_pred['pred_baseline'] = preds_baseline
_pred[f'pred_{METHOD}'] = preds_method
_pred.to_csv(os.path.join(OUTPUT_DIR, 'predictions_test20.csv'), index=False)

SUMMARY = {
    'method': METHOD,
    'split': {'train_rows': len(df_train), 'test_rows': len(df_test),
              'train_documents': int(df_train.instance_id.nunique()),
              'test_documents': int(df_test.instance_id.nunique())},
    'augmentation': AUGMENTATION_INFO,
    'classifier': CLASSIFIER, 'hyperparameters': HP,
    'baseline': {**info_baseline, **metrics(preds_baseline)},
    METHOD: {**info_method, **metrics(preds_method)},
    'delta_macro_f1': comparison['delta_macro_f1'], 'ci95_delta_by_document': comparison['ci95_delta'],
    'significant': comparison['significant'], 'environment': ENV_INFO,
}
with open(os.path.join(OUTPUT_DIR, 'experiment_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(SUMMARY, f, indent=2, ensure_ascii=False, default=float)

assert pd.util.hash_pandas_object(df_test, index=True).sum() == TEST_FINGERPRINT, 'The test set was modified.'
assert set(augmented_train_pairs.instance_id.str.replace(r'_synthetic.*$', '', regex=True)).isdisjoint(
    set(df_test.instance_id)), 'Leakage: an augmented pair comes from a test document.'
assert set(augmented_train_pairs.language) == set(LANGUAGES) and set(test_pairs.language) == set(LANGUAGES)
print('=== FINAL CHECKS PASSED: test set unchanged, no augmented pair from the test set, 11 languages ===')
print(f'Files written to {OUTPUT_DIR}:')
for name in sorted(os.listdir(OUTPUT_DIR)):
    print('  -', name)

# ----- output -----
# === FINAL CHECKS PASSED: test set unchanged, no augmented pair from the test set, 11 languages ===
# Files written to /kaggle/working/results_EASE:
#   - confusion_matrices.png
#   - ease_augmentation.png
#   - ease_relabelled_units.csv
#   - experiment_summary.json
#   - macro_f1_per_language.png
#   - overall_results_test20.csv
#   - per_language_results_test20.csv
#   - predictions_test20.csv
