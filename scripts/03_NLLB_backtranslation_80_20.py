# -*- coding: utf-8 -*-
"""
03 — NLLB-200 back-translation augmentation (80/20 split)

Python export of the executed Kaggle notebook (03_NLLB_backtranslation_80_20.ipynb).
Markdown cells are kept as comments; the output of each code cell is reproduced
as a comment block right after the cell. Figures are saved in figures/.
"""


# %% [markdown]
# # 03 — NLLB-200 back-translation augmentation (80/20 split)
#
# **Author:** Ansoumane Condé — Master's thesis, AIMS Senegal
#
#
# **Back-translation:** each claim is translated into a pivot language and back into its own language with **`facebook/nllb-200-distilled-600M`**, which produces a paraphrase with the same label. Pivot: French for English, English for the 10 other languages. All 11 languages are covered by NLLB-200 (Oromo: `gaz_Latn`).
#
# **Budget:** **+100% of the train rows in each of the 11 languages**: every train claim is back-translated in every language (671 per language, +7,381 pairs at most: the augmented train is up to twice the original one). **Fidelity:** chrF score (`sacrebleu`) between the original and the back-translated claim, kept only within [30; 97] (rejects poor translations and near-copies). A rejected claim is retried once with a second pivot (Spanish for English, French for the 10 other languages); claims that fail twice are dropped and the final count per language is reported. The added pair is (back-translated claim, original evidence) in the augmented language.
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
import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", 'sacrebleu'], check=True)

# ----- output -----
# Collecting sacrebleu
#   Downloading sacrebleu-2.6.0-py3-none-any.whl.metadata (39 kB)
# Collecting portalocker (from sacrebleu)
#   Downloading portalocker-4.4.2-py3-none-any.whl.metadata (10 kB)
# Requirement already satisfied: regex in /usr/local/lib/python3.13/dist-packages (from sacrebleu) (2025.11.3)
# Requirement already satisfied: tabulate>=0.8.9 in /usr/local/lib/python3.13/dist-packages (from sacrebleu) (0.9.0)
# Requirement already satisfied: numpy>=1.17 in /usr/local/lib/python3.13/dist-packages (from sacrebleu) (2.1.3)
# Requirement already satisfied: colorama in /usr/local/lib/python3.13/dist-packages (from sacrebleu) (0.4.6)
# Requirement already satisfied: lxml in /usr/local/lib/python3.13/dist-packages (from sacrebleu) (6.1.3)
# Downloading sacrebleu-2.6.0-py3-none-any.whl (100 kB)
# Downloading portalocker-4.4.2-py3-none-any.whl (129 kB)
# Installing collected packages: portalocker, sacrebleu
#    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 [sacrebleu]
# Successfully installed portalocker-4.4.2 sacrebleu-2.6.0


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

METHOD = 'NLLB'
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
#   "run_date_utc": "2026-11-16T15:22:04+00:00",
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
# Method: NLLB | outputs: /kaggle/working/results_NLLB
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
# Train: /kaggle/input/datasets/ansoumaneconde/memoire-data/dataset_train_80.csv -> 671 rows, 71 documents
# Test:  /kaggle/input/datasets/ansoumaneconde/memoire-data/dataset_test_20.csv -> 171 rows, 18 documents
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
# ## 4. NLLB-200 model and parameters


# %%
import torch
import sacrebleu
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

NLLB_MODEL = 'facebook/nllb-200-distilled-600M'
BT_TARGET = 1.00             # +100% of the train rows, in each of the 11 languages
CHRF_MIN, CHRF_MAX = 30.0, 97.0
NLLB_CODES = {'amharic': 'amh_Ethi', 'english': 'eng_Latn', 'hausa': 'hau_Latn', 'igbo': 'ibo_Latn',
              'oromo': 'gaz_Latn', 'shona': 'sna_Latn', 'swahili': 'swh_Latn', 'twi': 'twi_Latn',
              'wolof': 'wol_Latn', 'yoruba': 'yor_Latn', 'zulu': 'zul_Latn'}
PIVOT = {l: ('fra_Latn' if l == 'english' else 'eng_Latn') for l in LANGUAGES}
PIVOT_RETRY = {l: ('spa_Latn' if l == 'english' else 'fra_Latn') for l in LANGUAGES}
display(pd.DataFrame({'nllb_code': NLLB_CODES, 'pivot': PIVOT, 'retry_pivot': PIVOT_RETRY}))

_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
nllb_tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(_dev).eval()
nllb_model.generation_config.max_length = None   # length is set by max_new_tokens in generate()
print(f'{NLLB_MODEL} loaded on {_dev}.')


@torch.no_grad()
def translate(texts, src, tgt, batch_size=16):
    nllb_tok.src_lang = src
    out = []
    for i in range(0, len(texts), batch_size):
        enc = nllb_tok(texts[i:i + batch_size], return_tensors='pt', padding=True, truncation=True,
                       max_length=128).to(_dev)
        gen = nllb_model.generate(**enc, forced_bos_token_id=nllb_tok.convert_tokens_to_ids(tgt),
                                  max_new_tokens=128, num_beams=4)
        out.extend(nllb_tok.batch_decode(gen, skip_special_tokens=True))
    return out


def back_translate(texts, lang, pivot):
    return translate(translate(texts, NLLB_CODES[lang], pivot), pivot, NLLB_CODES[lang])


def chrf_ok(original, bt):
    if not bt or len(bt.split()) < 2:
        return False, 0.0
    s = sacrebleu.sentence_chrf(bt, [original]).score
    return CHRF_MIN <= s <= CHRF_MAX, s

# ----- output -----
#         nllb_code     pivot retry_pivot
# amharic  amh_Ethi  eng_Latn    fra_Latn
# english  eng_Latn  fra_Latn    spa_Latn
# hausa    hau_Latn  eng_Latn    fra_Latn
# igbo     ibo_Latn  eng_Latn    fra_Latn
# oromo    gaz_Latn  eng_Latn    fra_Latn
# shona    sna_Latn  eng_Latn    fra_Latn
# swahili  swh_Latn  eng_Latn    fra_Latn
# twi      twi_Latn  eng_Latn    fra_Latn
# wolof    wol_Latn  eng_Latn    fra_Latn
# yoruba   yor_Latn  eng_Latn    fra_Latn
# zulu     zul_Latn  eng_Latn    fra_Latn
# Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
# facebook/nllb-200-distilled-600M loaded on cuda:0.


# %% [markdown]
# ## 5. Back-translation in the 11 languages (80% train set only)


# %%
set_seed(SEED)
N_PER_LANGUAGE = round(len(df_train) * BT_TARGET)
print(f'Budget: +{BT_TARGET:.0%} of {len(df_train)} rows -> up to {N_PER_LANGUAGE} back-translated claims per language\n')

rows = df_train.reset_index(drop=True)
generated, stats, _t0 = [], [], time.time()
for lang in LANGUAGES:
    originals = rows[f'{lang}_claim'].tolist()
    candidates = back_translate(originals, lang, PIVOT[lang])
    results = [chrf_ok(o, c) for o, c in zip(originals, candidates)]
    pivots = [PIVOT[lang]] * len(rows)
    retry_idx = [i for i, (ok, _) in enumerate(results) if not ok]
    if retry_idx:
        retried = back_translate([originals[i] for i in retry_idx], lang, PIVOT_RETRY[lang])
        for i, c in zip(retry_idx, retried):
            ok, score = chrf_ok(originals[i], c)
            if ok:
                candidates[i], results[i], pivots[i] = c, (ok, score), PIVOT_RETRY[lang]
    n_lang = 0
    for i, (ok, score) in enumerate(results):
        if not ok:
            continue
        r = rows.loc[i]
        generated.append({'id': f"{r['id']}_bt_{lang}", 'instance_id': f"{r['instance_id']}_synthetic_bt",
                          'language': lang, 'claim': candidates[i], 'evidence': r[f'{lang}_evidence'],
                          'label': LABELS[r['class']], 'origin': 'nllb_bt', 'class': r['class'],
                          'original_claim': originals[i], 'pivot': pivots[i], 'chrf': round(score, 2)})
        n_lang += 1
    stats.append({'language': lang, 'kept': n_lang, 'target': N_PER_LANGUAGE,
                  'kept_first_pivot': sum(ok and p == PIVOT[lang] for p, (ok, _) in zip(pivots, results)),
                  'kept_retry_pivot': sum(ok and p == PIVOT_RETRY[lang] for p, (ok, _) in zip(pivots, results)),
                  'rejected': N_PER_LANGUAGE - n_lang})
    print(f'  {lang:8s}: {n_lang}/{N_PER_LANGUAGE} claims kept ({time.time() - _t0:.0f}s)')
rejected = sum(s_['rejected'] for s_ in stats)
del nllb_model
import gc; gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

df_bt = pd.DataFrame(generated)
if df_bt.empty:
    raise RuntimeError('No back-translated claim kept: check the NLLB model and the chrF band.')
df_stats = pd.DataFrame(stats).set_index('language')
print(f'\nTotal: {len(df_bt)} back-translated claims kept '
      f'({len(df_bt) / (N_PER_LANGUAGE * len(LANGUAGES)):.1%} of the target); '
      f'{rejected} rejected twice (chrF outside [{CHRF_MIN}; {CHRF_MAX}]).')
display(df_stats)
display(pd.crosstab(df_bt['language'], df_bt['class']).reindex(LANGUAGES).fillna(0).astype(int))

# ----- output -----
# Budget: +100% of 671 rows -> up to 671 back-translated claims per language
#
#   english : 647/671 claims kept (734s)
#   hausa   : 651/671 claims kept (1132s)
#   oromo   : 636/671 claims kept (1943s)
#   shona   : 667/671 claims kept (2280s)
#   swahili : 670/671 claims kept (2611s)
#   twi     : 501/671 claims kept (3129s)
#   wolof   : 219/671 claims kept (3920s)
#   yoruba  : 439/671 claims kept (4512s)
#   zulu    : 669/671 claims kept (4841s)
#
# Total: 6378 back-translated claims kept (86.4% of the target); 1003 rejected twice (chrF outside [30.0; 97.0]).
#           kept  target  kept_first_pivot  kept_retry_pivot  rejected
# language                                                            
# amharic    643     671               621                22        28
# english    647     671               625                22        24
# hausa      651     671               634                17        20
# igbo       636     671               611                25        35
# oromo      636     671               598                38        35
# shona      667     671               658                 9         4
# swahili    670     671               663                 7         1
# twi        501     671               459                42       170
# wolof      219     671               166                53       452
# yoruba     439     671               389                50       232
# zulu       669     671               662                 7         2
# class     Not_Enough_Information  refutes  supports
# language                                           
# amharic                      212      215       216
# english                      200      221       226
# hausa                        215      212       224
# igbo                         214      208       214
# oromo                        217      207       212
# shona                        217      224       226
# swahili                      218      226       226
# twi                          153      167       181
# wolof                         45       81        93
# yoruba                       157      137       145
# zulu                         218      226       225


# %% [markdown]
# ## 6. Examples, checks and addition to the 80% train set


# %%
print('Examples (original -> back-translated):\n')
for _, r in df_bt.groupby('language').head(1).iterrows():
    print(f'[{r.language} / {r["class"]}] chrF = {r.chrf:.1f}\n  Original:        {r.original_claim}\n  Back-translated: {r.claim}\n')

assert df_bt['chrf'].between(CHRF_MIN, CHRF_MAX).all()
assert set(df_bt['instance_id'].str.replace('_synthetic_bt', '', regex=False)).isdisjoint(set(df_test.instance_id))
_test_claims = set(pd.concat([df_test[f'{l}_claim'] for l in LANGUAGES]))
assert not df_bt['claim'].isin(_test_claims).any(), 'Leakage: back-translated claim identical to a test claim'

augmented_pairs = df_bt[['id', 'instance_id', 'language', 'claim', 'evidence', 'label', 'origin']]
augmented_train_pairs = pd.concat([train_pairs, augmented_pairs], ignore_index=True)
df_bt.to_csv(os.path.join(OUTPUT_DIR, 'nllb_backtranslated_claims.csv'), index=False)

AUGMENTATION_INFO = {
    'method': 'NLLB-200 back-translation', 'model': NLLB_MODEL, 'target': BT_TARGET,
    'chrf_band': [CHRF_MIN, CHRF_MAX], 'n_generated': int(len(df_bt)), 'n_rejected_chrf': int(rejected),
    'per_language': df_stats.to_dict(orient='index'), 'pivots': PIVOT, 'retry_pivots': PIVOT_RETRY,
    'original_train_pairs': int(len(train_pairs)), 'augmented_train_pairs': int(len(augmented_train_pairs)),
}
print(f'Train: {len(train_pairs)} pairs + {len(augmented_pairs)} back-translated pairs = {len(augmented_train_pairs)} '
      f'(+{len(augmented_pairs) / len(train_pairs):.1%}). Test set unchanged.')

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
df_stats[['kept', 'target']].plot.bar(ax=axes[0], rot=35)
axes[0].set_title('Back-translated claims kept per language (target = +100%)')
df_bt['chrf'].plot.hist(ax=axes[1], bins=25, color='#16a34a'); axes[1].set_title('chrF distribution (kept claims)')
plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'nllb_augmentation.png'), dpi=200); plt.show()

# ----- output -----
# Examples (original -> back-translated):
#
# [amharic / supports] chrF = 45.2
#   Original:        የዓለም ጤና ድርጅት የመከላከያ ኬሞቴራፒ፣ የግለሰብ ጒዳይ አያያዝ፣ የቫይረሱ ተላላፊዎችን መቈጣጠር፣ የእንስሳት ህክምና የሕዝብ ጤና እና የውኃ፣ የንፅህና እና የንፅህና አጠባበቅን ጨምሮ ወሳኝ የሆኑ ጣልቃ ገብነቶች በተቀናጀ መልኩ እንዲስፋፉ በማድረግ የሕዝብ ጤና ዘርፎችን ለመርዳት ይፈልጋል።
#   Back-translated: የዓለም ጤና ድርጅት የህዝብ ጤና ዘርፎችን ለመርዳት ወሳኝ ጣልቃ ገብነቶችን በማቀናጀት ይሞክራል ፣ ይህም የመከላከያ ኬሞቴራፒን ፣ የጉዳይ አያያዝን ፣ የቫይረስ ቁጥጥርን ፣ የእንስሳት ሕክምናን ፣ የህዝብ ጤና እና ውሃ ፣ የንፅህና እና የንፅህና ስርዓትን ያጠቃልላል ።
#
# [english / supports] chrF = 81.5
#   Original:        The WHO wishes to assist public health sectors through coordinated scale up of vital interventions including preventative chemotherapy, individual case management, vector control, veterinary public health and water, sanitation and hygiene.
#   Back-translated: WHO wants to help the public health sectors by coordinated intensification of vital interventions, including preventive chemotherapy, individual case management, vector control, veterinary public health and water, sanitation and hygiene.
#
# [hausa / supports] chrF = 51.0
#   Original:        Hukumar Lafiya ta Duniya WHO tana da burin taimkon cibiyoyin lafiya na jama'a ta tsararriyar hanyar faɗaɗa ɗaukin da suke kai wa masu muhimmanci ta hanyar kemoterafi na kariya kula da marasa lafiya ɗaya bayan ɗaya, hana yaɗuwar kwari masu ɗauke da cuta, lafiyar dabbobi ta jama’a da kuma tsaftar ruwa, tsaftar muhalli da tsaftar jiki.
#   Back-translated: Hukumar Lafiya ta Duniya (WHO) tana nufin taimakawa cibiyoyin kiwon lafiyar jama'a ta hanyar fadada damar samun kulawa mai mahimmanci ta hanyar maganin sinadarai don kare marasa lafiya daban-daban, hana yaduwar cututtukan cututtuka, kiwon lafiyar dabbobi na jama'a da tsaftacewa, tsabtace muhalli da tsabtace jiki.
#
# [igbo / supports] chrF = 75.0
#   Original:        WHO chọrọ inyere ngalaba ahụike ọha aka site n'ịchịkọta ọnụ ọgụgụ dị mkpa gụnyere ọgwụ mgbochi, njikwa nsogbu nke onye ọbụla, njikwa ihe na-ebufe ọrịa, ahụike ọha na eze na mmiri, idebe gburugburu ọcha na ịdị ọcha.
#   Back-translated: WHO chọrọ inyere ngalaba ahụike ọha aka site n'ịnakọta data dị mkpa gụnyere ọgwụ mgbochi, njikwa nsogbu nke onye ọ bụla, njikwa ọrịa na-efe efe, ahụike ọha na mmiri, ịdị ọcha gburugburu ebe obibi na ịdị ọcha.
#
# [oromo / supports] chrF = 49.0
#   Original:        Dhaabbanni Fayyaa Addunyaa tarkaanfiiwwan qindoominaa kanneen akka keemooteeraappii ittisaa, deeggarsa rakkoo addaa, dhiheessii bishaaniifi qulqullinaa babal’isuun dhaabbilee fayyaa hawaasaa deeggaruuf hawwa.
#   Back-translated: Dhaabbanni Fayyaa Addunyaa qophiiwwan fayyaa hawaasaaf ta'an kan akka kemooloojii ittisuu, gargaarsa ariifachiisaa, bishaan dhiyeessuu fi qulqullina qulqullinaa jajjabeessuudhaan deeggarsa gochuuf yaalaa jira.
#
# [shona / supports] chrF = 48.7
#   Original:        Sangano reWHO rinoda kubatsira mapoka anoita zvehutano hweveruzhinji kubudikidza nekuwedzera kupindira kwakarongwa kunosanganisira mishonga yekudzivirira chirwere chegomarara, kuongorora nhau yemurwere woga woga akazvimirira, danho revector control pachirungu, hutano hwezvipfuyo nemvura, kuchenesa nehutsanana.
#   Back-translated: WHO inotarisira kubatsira mapoka ehutano hweveruzhinji nekuwedzera zviito zvakarongwa zvinosanganisira majekiseni ekenza, kuzivisa kwevarwere vakazvimiririra, kutonga kwevector muChirungu, hutano hwemhuka nemvura, hutsanana uye hutsanana.
#
# [swahili / supports] chrF = 81.5
#   Original:        WHO inataka kusaidia sekta za afya ya umma kupitia viwango vya kuratibu uingiliaji muhimu ikiwa ni pamoja na chemotherapy ya kinga, usimamizi wa kesi ya mtu binafsi, udhibiti wa vekta, afya ya umma na maji, usafi wa mazingira na usafi binafsi.
#   Back-translated: WHO inataka kusaidia sekta za afya ya umma kupitia viwango vya kuratibu hatua muhimu ikiwa ni pamoja na matibabu ya immunotherapy chemotherapy, usimamizi wa kesi binafsi, udhibiti wa vector, afya ya umma na maji, usafi wa mazingira na usafi wa kibinafsi.
#
# [twi / supports] chrF = 31.1
#   Original:        WHO foɔ no pɛsɛ wɔboa aban apɔmuden beaeɛ ahodoɔ ɛnam nkabomkuo mpagya wɔ nkitahodie a ɛhia a kokram ayaresa nsianɔ ka ho bi, nipa asɛm nhwɛsoɔ, sɛ wɔdi mmoawa wɔ de nyarewa sane so, mmoa ho ayarehwɛ aban apɔmuden ne nsuo, ahoteɛ ne ahonidie.
#   Back-translated: WHO afotu no botae ne sɛ wɔbɛboa ɔman apɔwmuden adwumayɛbea ahorow no wɔ adwumaden mu de adi nsɛm a ɛho hia te sɛ kokoram ho aduruyɛ a enni hɔ ho dwuma, te sɛ onipa rights, yare a ɛkyere nnipa, mmoa yiyedi, ɔman apɔwmuden ne nsu, ahotew ne ahotew ho dwuma.
#
# [wolof / refutes] chrF = 30.1
#   Original:        Amul benn njariñ aar wérgi-yaramu nit ci jafe-jafe yi bawoo ci produit chimik yuñu baña jëfandikoo bu baax, moo tax fàww ñu jël ay matuwaay yu bari ci loolu.
#   Back-translated: Amul soxla ngir sàmm njariñum nit ci njariñug kemikal yi ñu dul jëfandikoo ci yoon wu jub, kon war a jëfandikoo ay yar yu bare ngir jëfandikoo loolu.
#
# [yoruba / supports] chrF = 47.2
#   Original:        WHO gbèrò láti ran àwọn ẹ̀kan ìlera àwùjọ lọ́wọ́ nípasẹ̀ ìdásí tí ó lágbára tí ó sì létò pẹ̀lú ìdèènà pẹ̀lú ògùn apa-jẹjẹrẹ-mọ́lẹ̀, àmójútó ìṣẹ̀lẹ̀ oníkálùkù, àmójútó àwọn kòkòrò tó ń fà á, ìtọ́jú àwọn ẹranko àwùjọ àti omi, ìtọ́jú àyíká àti ìmọ́tótó.
#   Back-translated: Àjọ WHO ní ète láti ran àwọn àjọ ìlera àwùjọ lọ́wọ́ nípasẹ̀ ìgbòkègbodò tó lágbára tó sì wà ní ìbámu pẹ̀lú àwọn oògùn apakòkòrò àrùn, ìtọ́jú àwọn ìṣẹ̀lẹ̀ ẹnì kọ̀ọ̀kan, ìtọ́jú àwọn kòkòrò, ìtọ́jú àwọn ẹranko àti omi àwùjọ, ìtọ́jú àyíká àti ìmọ́tótótótótótótótótótótótótótótótótótótótótótótótótótótótótótótótó
#
# [zulu / supports] chrF = 60.6
#   Original:        IHOH iyafuna ukusiza imikhakha yezempilo yomphakathi ngokuhlanganiswa kokukhuphuka kwezinyathelo ezibalulekile kuhlanganise ne-chemotherapy yokuvikela, ukuphathwa kwezehlakalo ngakunye, ukulawulwa kwezikhohlela, impilo yomphakathi yezilwane kanye namanzi, ukuhlanza nokuhlanzeka.
#   Back-translated: I-HOH ihlose ukusiza imikhakha yezempilo yomphakathi ngenhlanganisela yezinyathelo ezibaluleke kakhulu ezibandakanya ukwelashwa kwamakhemikhali okuvimbelayo, ukuphathwa kwezigameko, ukulawulwa kokukhwehlela, impilo yezilwane yomphakathi namanzi, inhlanzeko nenhlanzeko.
#
# Train: 7381 pairs + 6378 back-translated pairs = 13759 (+86.4%). Test set unchanged.
# [figure saved: figures/03_NLLB_backtranslation_80_20_fig01.png]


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
# classifier.out_proj.weight | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1, 1024]) vs model:torch.Size([3, 1024])
# classifier.out_proj.bias   | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1]) vs model:torch.Size([3])            
#
# Notes:
# - MISMATCH:	ckpt weights were loaded, but they did not match the original empty weight shapes.
# [transformers] `use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.
# [baseline] epoch 1/2: mean loss = 0.5372 (619s elapsed)
# [baseline] epoch 2/2: mean loss = 0.2884 (1237s elapsed)
# [baseline] training done: 7381 pairs, 1237s.


# %%
# Run 2: original 80% train + augmented examples
preds_method, info_method = train_and_predict_test(augmented_train_pairs, METHOD)

# ----- output -----
# [transformers] You passed `num_labels=3` which is incompatible to the `id2label` map of length `1`.
# [transformers] XLMRobertaForSequenceClassification LOAD REPORT from: BAAI/bge-reranker-v2-m3
# Key                        | Status   |                                                                                         
# ---------------------------+----------+-----------------------------------------------------------------------------------------
# classifier.out_proj.weight | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1, 1024]) vs model:torch.Size([3, 1024])
# classifier.out_proj.bias   | MISMATCH | Reinit due to size mismatch - ckpt: torch.Size([1]) vs model:torch.Size([3])            
#
# Notes:
# - MISMATCH:	ckpt weights were loaded, but they did not match the original empty weight shapes.
# [NLLB] epoch 1/2: mean loss = 0.4891 (1151s elapsed)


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
comparison = compare(preds_baseline, preds_method, 'NLLB')

# ----- output -----
# === BASELINE (original train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.964     0.946     0.955       627
#                refutes      0.723     0.774     0.747       627
#               supports      0.788     0.748     0.768       627
#
#               accuracy                          0.822      1881
#              macro avg      0.825     0.822     0.823      1881
#           weighted avg      0.825     0.822     0.823      1881
#
# [previous line repeated 1 more times]
# === NLLB (original + augmented train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.949     0.971     0.960       627
#                refutes      0.753     0.738     0.746       627
#               supports      0.774     0.770     0.772       627
#
#               accuracy                          0.827      1881
#              macro avg      0.825     0.827     0.826      1881
#           weighted avg      0.825     0.827     0.826      1881
#
# [previous line repeated 1 more times]
# [figure saved: figures/03_NLLB_backtranslation_80_20_fig02.png]
# === Overall comparison (20% test) ===
#           accuracy  macro_f1  f1_Not_Enough_Information  f1_refutes  \
# run                                                                   
# baseline    0.8224    0.8233                     0.9549      0.7473   
# NLLB        0.8267    0.8259                     0.9598      0.7456   
#
#           f1_supports  
# run                    
# baseline       0.7676  
# NLLB           0.7722  
# Macro-F1 difference (NLLB - baseline): +0.0026 [95% CI by document: -0.0155; +0.0188] -> NOT significant at document level (18 test documents).
#
# === Macro-F1 per language (20% test) ===
#           macro_f1_baseline  macro_f1_NLLB   delta
# language                                          
# amharic              0.8728         0.8522 -0.0206
# english              0.8951         0.9300  0.0349
# hausa                0.8655         0.8472 -0.0182
# igbo                 0.8041         0.8067  0.0026
# oromo                0.8150         0.8251  0.0101
# shona                0.7861         0.7686 -0.0175
# swahili              0.8883         0.8935  0.0052
# twi                  0.7766         0.7585 -0.0181
# wolof                0.7953         0.7720 -0.0233
# yoruba               0.7402         0.7754  0.0351
# zulu                 0.8136         0.8526  0.0390
# [figure saved: figures/03_NLLB_backtranslation_80_20_fig03.png]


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
# Files written to /kaggle/working/results_NLLB:
#   - confusion_matrices.png
#   - experiment_summary.json
#   - macro_f1_per_language.png
#   - nllb_augmentation.png
#   - nllb_backtranslated_claims.csv
#   - overall_results_test20.csv
#   - per_language_results_test20.csv
#   - predictions_test20.csv
