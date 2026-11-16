# -*- coding: utf-8 -*-
"""
02 — ALP data augmentation (80/20 split, 11 languages)

Python export of the executed Kaggle notebook (02_ALP_80_20.ipynb).
Markdown cells are kept as comments; the output of each code cell is reproduced
as a comment block right after the cell. Figures are saved in figures/.
"""


# %% [markdown]
# # 02 — ALP data augmentation (80/20 split, 11 languages)
#
# **Author:** Ansoumane Condé — Master's thesis, AIMS Senegal
#
#
# **ALP** (*Data Augmentation using Lexicalized PCFGs for Few-Shot Text Classification*, Kim et al., AAAI 2022): training sentences are parsed, **subtrees (NP / VP / PP) are exchanged between sentences of the same class** (which preserves the label by construction), and a few words are replaced by **WordNet synonyms**.
#
# **Coverage of the 11 languages:** ALP needs a constituency parser and WordNet, which are reliably available only for **English**. Since the corpus is **parallel** (each row holds the same claim in the 11 languages), ALP is applied as follows:
# - **English:** ALP directly on `english_claim` (Stanza constituency parser, subtree exchange, WordNet synonyms);
# - **the other 10 languages:** the ALP sentence is generated from the English claim **of the same row** and **translated into the target language with NLLB-200** (`facebook/nllb-200-distilled-600M`). The added pair is (translated ALP claim, evidence in that language), with the label of the row.
#
# **Quality filters:** (1) in English, cosine similarity (`all-MiniLM-L6-v2`) ≥ 0.60 between the ALP sentence and the original claim; (2) for the other 10 languages, a **round-trip check**: the translation is translated back into English and must stay close to the English ALP sentence (similarity ≥ 0.60); empty, unchanged or failed translations are rejected.
#
# **Budget:** **+100% of the train rows in each of the 11 languages** (671 new claims per language, +7,381 pairs: the augmented train is twice the original one), proportional to the classes. Duplicate generated sentences are discarded. Limitation: for the 10 African languages the syntactic exchange is done on the English pivot, not directly in the language.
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

METHOD = 'ALP'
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
#   "run_date_utc": "2026-11-16T15:00:51+00:00",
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
# Method: ALP | outputs: /kaggle/working/results_ALP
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
# Train: /kaggle/input/datasets/fatoumataconde/memoire-data/dataset_train_80.csv -> 671 rows, 71 documents
# Test:  /kaggle/input/datasets/fatoumataconde/memoire-data/dataset_test_20.csv -> 171 rows, 18 documents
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
# ## 4. ALP resources: English parser (Stanza) and NLLB-200 translator


# %%
import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", '-q', 'stanza'], check=True)
import copy
import nltk
import stanza
from nltk import Tree

for resource in ['wordnet', 'omw-1.4']:
    nltk.download(resource, quiet=True)
from nltk.corpus import wordnet as wn

ALP_TARGET = 1.00             # +100% of the train rows, in each of the 11 languages
SIM_THRESHOLD = 0.60          # English ALP sentence vs original English claim
ROUNDTRIP_THRESHOLD = 0.60    # back-translated sentence vs English ALP sentence
SIM_MODEL = 'all-MiniLM-L6-v2'
NLLB_MODEL = 'facebook/nllb-200-distilled-600M'
CATEGORIES = ('NP', 'VP', 'PP')
NLLB_CODES = {'amharic': 'amh_Ethi', 'english': 'eng_Latn', 'hausa': 'hau_Latn', 'igbo': 'ibo_Latn',
              'oromo': 'gaz_Latn', 'shona': 'sna_Latn', 'swahili': 'swh_Latn', 'twi': 'twi_Latn',
              'wolof': 'wol_Latn', 'yoruba': 'yor_Latn', 'zulu': 'zul_Latn'}

display(pd.DataFrame([{'language': l,
                       'ALP mode': 'direct ALP (Stanza + WordNet)' if l == 'english'
                       else 'ALP on the parallel English claim + NLLB-200 translation',
                       'nllb_code': NLLB_CODES[l]} for l in LANGUAGES]).set_index('language'))


class StanzaParser:
    """Stanza English constituency parser; Penn Treebank-style trees converted to nltk.Tree."""

    def __init__(self):
        stanza.download('en', processors='tokenize,pos,constituency', verbose=False)
        self.nlp = stanza.Pipeline('en', processors='tokenize,pos,constituency', tokenize_no_ssplit=True,
                                   use_gpu=torch.cuda.is_available(), verbose=False)

    def parse(self, sentence):
        doc = self.nlp(str(sentence))
        if not doc.sentences:
            return None
        try:
            return Tree.fromstring(str(doc.sentences[0].constituency))
        except ValueError:
            return None


_t0 = time.time()
parser_en = StanzaParser()
print(f'Stanza parser ready ({time.time() - _t0:.1f}s). Example tree:')
parser_en.parse('Malaria is transmitted by the bite of infected mosquitoes.').pretty_print()

from sentence_transformers import SentenceTransformer, util as st_util
sim_model = SentenceTransformer(SIM_MODEL)

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
_dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
nllb_tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(_dev).eval()
nllb_model.generation_config.max_length = None   # length is set by max_new_tokens in generate()
print(f'{NLLB_MODEL} loaded on {_dev}.')


@torch.no_grad()
def translate(texts, src, tgt, batch_size=16):
    if not texts:
        return []
    nllb_tok.src_lang = src
    out = []
    for i in range(0, len(texts), batch_size):
        enc = nllb_tok(texts[i:i + batch_size], return_tensors='pt', padding=True, truncation=True,
                       max_length=128).to(_dev)
        gen = nllb_model.generate(**enc, forced_bos_token_id=nllb_tok.convert_tokens_to_ids(tgt),
                                  max_new_tokens=128, num_beams=4)
        out.extend(nllb_tok.batch_decode(gen, skip_special_tokens=True))
    return out


def similarity(a, b):
    e = sim_model.encode([a, b])
    return float(st_util.cos_sim(e[0], e[1]))

# ----- output -----
#                                                    ALP mode nllb_code
# language                                                             
# amharic   ALP on the parallel English claim + NLLB-200 t...  amh_Ethi
# english                       direct ALP (Stanza + WordNet)  eng_Latn
# hausa     ALP on the parallel English claim + NLLB-200 t...  hau_Latn
# igbo      ALP on the parallel English claim + NLLB-200 t...  ibo_Latn
# oromo     ALP on the parallel English claim + NLLB-200 t...  gaz_Latn
# shona     ALP on the parallel English claim + NLLB-200 t...  sna_Latn
# swahili   ALP on the parallel English claim + NLLB-200 t...  swh_Latn
# twi       ALP on the parallel English claim + NLLB-200 t...  twi_Latn
# wolof     ALP on the parallel English claim + NLLB-200 t...  wol_Latn
# yoruba    ALP on the parallel English claim + NLLB-200 t...  yor_Latn
# zulu      ALP on the parallel English claim + NLLB-200 t...  zul_Latn
# Stanza parser ready (4.5s). Example tree:
#                             ROOT                                         
#                              |                                            
#                              S                                           
#     _________________________|_________________________________________   
#    |             VP                                                    | 
#    |      _______|_______                                              |  
#    |     |               VP                                            | 
#    |     |        _______|____________                                 |  
#    |     |       |                    PP                               | 
#    |     |       |        ____________|____                            |  
#    |     |       |       |                 NP                          | 
#    |     |       |       |         ________|_____                      |  
#    |     |       |       |        |              PP                    | 
#    |     |       |       |        |         _____|______               |  
#    NP    |       |       |        NP       |            NP             | 
#    |     |       |       |    ____|___     |      ______|______        |  
#    NN   VBZ     VBN      IN  DT       NN   IN   VBN           NNS      . 
#    |     |       |       |   |        |    |     |             |       |  
# Malaria  is transmitted  by the      bite  of infected     mosquitoes  . 
#
# [previous line repeated 1 more times]
# facebook/nllb-200-distilled-600M loaded on cuda:0.


# %% [markdown]
# ## 5. ALP functions: subtree exchange and synonyms


# %%
def subtrees(tree, path=()):
    found = []
    for i, child in enumerate(tree):
        if isinstance(child, Tree):
            if child.label() in CATEGORIES and len(child.leaves()) > 1:
                found.append((path + (i,), child))
            found.extend(subtrees(child, path + (i,)))
    return found


def replace_subtree(tree, path, new):
    t = copy.deepcopy(tree)
    node = t
    for i in path[:-1]:
        node = node[i]
    node[path[-1]] = copy.deepcopy(new)
    return t


_ATTACHED = {'.', ',', '!', '?', ';', ':', ')', "n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}
_PTB = {'-LRB-': '(', '-RRB-': ')', '-LSB-': '[', '-RSB-': ']', '``': '"', "''": '"'}


def to_text(tree):
    tokens = []
    for w in (_PTB.get(x, x) for x in tree.leaves()):
        if tokens and (w in _ATTACHED or w.startswith("'")):
            tokens[-1] += w
        else:
            tokens.append(w)
    sentence = ' '.join(tokens)
    return sentence[:1].upper() + sentence[1:]


_POS_WN = {'NN': wn.NOUN, 'NNS': wn.NOUN, 'JJ': wn.ADJ, 'RB': wn.ADV, 'VB': wn.VERB, 'VBZ': wn.VERB,
           'VBP': wn.VERB, 'VBD': wn.VERB, 'VBG': wn.VERB, 'VBN': wn.VERB}


def synonym(word, tag, rng):
    pos = _POS_WN.get(tag)
    synsets = wn.synsets(word.lower(), pos=pos) if pos else []
    if not synsets:
        return word
    candidates = sorted({l.replace('_', ' ') for l in synsets[0].lemma_names()
                         if l.lower() != word.lower() and l.isalpha()})
    if not candidates:
        return word
    choice = rng.choice(candidates)
    return choice.capitalize() if word[:1].isupper() else choice


def replace_synonyms(tree, share, rng):
    t = copy.deepcopy(tree)
    leaves = [p for p in t.treepositions('leaves') if isinstance(t[p[:-1]], Tree) and t[p[:-1]].label() in _POS_WN]
    for p in rng.sample(leaves, min(round(len(leaves) * share), len(leaves))):
        parent = t[p[:-1]]
        parent[0] = synonym(parent[0], parent.label(), rng)
    return t


def generate(idx, trees, pool, rng, synonym_share=0.15):
    """Exchange one subtree of the frame sentence with a subtree from ANOTHER sentence of the same class."""
    frame = trees[idx]
    frame_subtrees = subtrees(frame)
    cats = [c for c in CATEGORIES if any(s.label() == c for _, s in frame_subtrees)
            and any(j != idx for j, _ in pool.get(c, []))]
    if not cats:
        return None, None
    cat = rng.choice(cats)
    path, _ = rng.choice([(p, s) for p, s in frame_subtrees if s.label() == cat])
    _, donor = rng.choice([(j, s) for j, s in pool[cat] if j != idx])
    sentence = to_text(replace_synonyms(replace_subtree(frame, path, donor), synonym_share, rng))
    if sentence.strip().lower() == to_text(frame).strip().lower():
        return None, None
    return sentence, cat


def is_faithful(sentence, frame):
    if not sentence or len(sentence.split()) < 3:
        return False, 0.0
    s = similarity(frame, sentence)
    return s >= SIM_THRESHOLD, s


print('ALP functions ready.')

# ----- output -----
# ALP functions ready.


# %% [markdown]
# ## 6. Parsing the English claims of the 80% train set (per class)


# %%
class_counts = df_train['class'].value_counts()
trees_by_class, pools, rows_by_class, parse_failures = {}, {}, {}, 0
_t0 = time.time()
for cls in class_counts.index:
    rows = df_train[df_train['class'] == cls].reset_index(drop=True)
    trees = [parser_en.parse(t) for t in rows['english_claim']]
    parse_failures += sum(t is None for t in trees)
    pool = {c: [] for c in CATEGORIES}
    for j, t in enumerate(trees):
        if t is not None:
            for _, s in subtrees(t):
                pool[s.label()].append((j, s))
    rows_by_class[cls], trees_by_class[cls], pools[cls] = rows, trees, pool
    print(f'  {cls:24s}: {len(trees)} claims parsed, {sum(t is None for t in trees)} failures, '
          f'NP/VP/PP subtrees = {[len(pool[c]) for c in CATEGORIES]}')
print(f'Parsing done in {time.time() - _t0:.0f}s ({parse_failures} claims could not be parsed and are skipped).')


def english_alp_candidates(cls, n, rng, seen, max_tries_factor=10):
    """n new English ALP sentences of class `cls` (not in `seen`) that pass the similarity filter."""
    rows, trees, pool = rows_by_class[cls], trees_by_class[cls], pools[cls]
    found, rejected, tries = [], 0, 0
    while len(found) < n and tries < n * max_tries_factor + 50:
        tries += 1
        idx = rng.randrange(len(trees))
        if trees[idx] is None:
            continue
        sentence, cat = generate(idx, trees, pool, rng)
        if sentence is None or sentence in seen:
            continue
        ok, sim = is_faithful(sentence, rows.loc[idx, 'english_claim'])
        if not ok:
            rejected += 1
            continue
        seen.add(sentence)
        found.append({'idx': idx, 'alp_en': sentence, 'category': cat, 'sim_en': sim})
    return found, rejected

# ----- output -----
#   supports                : 227 claims parsed, 0 failures, NP/VP/PP subtrees = [1869, 961, 820]
#   refutes                 : 226 claims parsed, 0 failures, NP/VP/PP subtrees = [1276, 780, 576]
#   Not_Enough_Information  : 218 claims parsed, 0 failures, NP/VP/PP subtrees = [1128, 738, 478]
# Parsing done in 108s (0 claims could not be parsed and are skipped).


# %% [markdown]
# ## 7. ALP generation in the 11 languages (80% train set only)


# %%
rng = random.Random(SEED)
set_seed(SEED)
N_PER_LANGUAGE = round(len(df_train) * ALP_TARGET)
target_per_class = {c: round(N_PER_LANGUAGE * n / len(df_train)) for c, n in class_counts.items()}
print(f'Target: +{ALP_TARGET:.0%} of {len(df_train)} rows = {N_PER_LANGUAGE} claims per language; '
      f'per class: {target_per_class}\n')

generated, stats, _t0 = [], [], time.time()
for lang in LANGUAGES:
    code_l = NLLB_CODES[lang]
    rej_sim = rej_rt = 0
    seen_en, seen_target = set(), set()
    for cls in class_counts.index:
        rows, target, kept, rounds = rows_by_class[cls], target_per_class[cls], [], 0
        while len(kept) < target and rounds < 6:
            rounds += 1
            missing = target - len(kept)
            cands, rej = english_alp_candidates(cls, missing if lang == 'english' else int(missing * 1.5) + 2, rng, seen_en)
            rej_sim += rej
            if lang == 'english':
                kept += [{**c, 'claim': c['alp_en'], 'sim_roundtrip': None} for c in cands]
                continue
            translated = translate([c['alp_en'] for c in cands], 'eng_Latn', code_l)
            back = translate(translated, code_l, 'eng_Latn')
            for c, t, b in zip(cands, translated, back):
                original = rows.loc[c['idx'], f'{lang}_claim']
                sim_rt = similarity(c['alp_en'], b) if b else 0.0
                if (not t or len(t.split()) < 3 or t.strip() == str(original).strip() or t in seen_target
                        or sim_rt < ROUNDTRIP_THRESHOLD):
                    rej_rt += 1
                    continue
                if len(kept) < target:
                    seen_target.add(t)
                    kept.append({**c, 'claim': t, 'sim_roundtrip': sim_rt})
        for k, c in enumerate(kept):
            r = rows.loc[c['idx']]
            generated.append({'id': f"{r['id']}_alp_{lang}{k:03d}", 'instance_id': f"{r['instance_id']}_synthetic_alp",
                              'language': lang, 'claim': c['claim'], 'evidence': r[f'{lang}_evidence'],
                              'label': LABELS[cls], 'origin': 'alp', 'class': cls,
                              'original_claim': r[f'{lang}_claim'], 'original_claim_en': r['english_claim'],
                              'alp_en': c['alp_en'], 'exchanged_category': c['category'],
                              'sim_en': round(c['sim_en'], 4),
                              'sim_roundtrip': None if c['sim_roundtrip'] is None else round(c['sim_roundtrip'], 4)})
    n_lang = sum(g['language'] == lang for g in generated)
    stats.append({'language': lang, 'generated': n_lang, 'target': N_PER_LANGUAGE,
                  'rejected_similarity_en': rej_sim, 'rejected_roundtrip': rej_rt})
    print(f'  {lang:8s}: {n_lang}/{N_PER_LANGUAGE} claims kept ({time.time() - _t0:.0f}s)')

df_alp = pd.DataFrame(generated)
if df_alp.empty:
    raise RuntimeError('No ALP claim kept: check the parser, NLLB and the thresholds.')
df_stats = pd.DataFrame(stats).set_index('language')
print(f'\nTotal: {len(df_alp)} ALP claims in {df_alp.language.nunique()} languages.')
display(df_stats)
display(pd.crosstab(df_alp['language'], df_alp['class']).reindex(LANGUAGES).fillna(0).astype(int))
del nllb_model
import gc; gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ----- output -----
# Target: +100% of 671 rows = 671 claims per language; per class: {'supports': 227, 'refutes': 226, 'Not_Enough_Information': 218}
#
#   amharic : 671/671 claims kept (603s)
#   english : 671/671 claims kept (611s)
#   hausa   : 671/671 claims kept (1293s)
#   igbo    : 671/671 claims kept (1888s)
#   oromo   : 671/671 claims kept (2702s)
#   shona   : 671/671 claims kept (3279s)
#   swahili : 671/671 claims kept (3807s)
#   twi     : 671/671 claims kept (4477s)
#   wolof   : 655/671 claims kept (6162s)
#   yoruba  : 671/671 claims kept (6933s)
#   zulu    : 671/671 claims kept (7474s)
#
# Total: 7365 ALP claims in 11 languages.
#           generated  target  rejected_similarity_en  rejected_roundtrip
# language                                                               
# amharic         671     671                     434                  66
# english         671     671                     267                   0
# hausa           671     671                     397                 107
# igbo            671     671                     428                 122
# oromo           671     671                     449                 314
# shona           671     671                     399                  90
# swahili         671     671                     395                  62
# twi             671     671                     485                 391
# wolof           655     671                     806                1174
# yoruba          671     671                     422                 299
# zulu            671     671                     409                  35
# class     Not_Enough_Information  refutes  supports
# language                                           
# amharic                      218      226       227
# english                      218      226       227
# hausa                        218      226       227
# igbo                         218      226       227
# oromo                        218      226       227
# shona                        218      226       227
# swahili                      218      226       227
# twi                          218      226       227
# wolof                        202      226       227
# yoruba                       218      226       227
# zulu                         218      226       227


# %% [markdown]
# ## 8. Examples, checks and addition to the 80% train set


# %%
print('Examples (one per language):\n')
for _, r in df_alp.groupby('language').head(1).iterrows():
    print(f'[{r.language} / {r["class"]} | exchanged {r.exchanged_category}]')
    print(f'  Original (en): {r.original_claim_en}')
    print(f'  ALP (en):      {r.alp_en}')
    if r.language != 'english':
        print(f'  Original ({r.language[:3]}): {r.original_claim}')
        print(f'  ALP ({r.language[:3]}):      {r.claim}  [round-trip similarity = {r.sim_roundtrip:.2f}]')
    print()

assert (df_alp['sim_en'] >= SIM_THRESHOLD).all()
_non_en = df_alp[df_alp.language != 'english']
assert (_non_en['sim_roundtrip'] >= ROUNDTRIP_THRESHOLD).all()
assert not df_alp.duplicated(subset=['language', 'claim']).any(), 'Duplicate generated claims'
assert set(df_alp['instance_id'].str.replace('_synthetic_alp', '', regex=False)).isdisjoint(set(df_test.instance_id))
_test_claims = set(pd.concat([df_test[f'{l}_claim'] for l in LANGUAGES]))
assert not df_alp['claim'].isin(_test_claims).any(), 'Leakage: generated claim identical to a test claim'
_missing = [l for l in LANGUAGES if l not in set(df_alp.language)]
print('Languages without any ALP claim:', _missing or 'none (all 11 languages augmented)')

augmented_pairs = df_alp[['id', 'instance_id', 'language', 'claim', 'evidence', 'label', 'origin']]
augmented_train_pairs = pd.concat([train_pairs, augmented_pairs], ignore_index=True)
df_alp.to_csv(os.path.join(OUTPUT_DIR, 'alp_generated_claims_11_languages.csv'), index=False)

AUGMENTATION_INFO = {
    'method': 'ALP (direct for English; ALP on English + NLLB-200 translation for 10 languages)',
    'languages_augmented': sorted(df_alp.language.unique()), 'target_per_language': ALP_TARGET,
    'sim_threshold_en': SIM_THRESHOLD, 'roundtrip_threshold': ROUNDTRIP_THRESHOLD,
    'sim_model': SIM_MODEL, 'translation_model': NLLB_MODEL, 'parser': 'stanza (en, constituency)',
    'n_generated': int(len(df_alp)), 'n_unparsed_claims': int(parse_failures),
    'per_language': df_stats.to_dict(orient='index'),
    'original_train_pairs': int(len(train_pairs)), 'augmented_train_pairs': int(len(augmented_train_pairs)),
}
print(f'Train: {len(train_pairs)} pairs + {len(augmented_pairs)} ALP pairs = {len(augmented_train_pairs)} '
      f'(+{len(augmented_pairs) / len(train_pairs):.1%}). Test set unchanged.')

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
df_stats[['generated', 'target']].plot.bar(ax=axes[0], rot=35)
axes[0].set_title('ALP claims kept per language (target = +100%)')
_non_en['sim_roundtrip'].plot.hist(ax=axes[1], bins=20, color='#3b82f6')
axes[1].axvline(ROUNDTRIP_THRESHOLD, color='red', ls='--')
axes[1].set_title('Round-trip similarity (10 translated languages)')
plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'alp_augmentation.png'), dpi=200); plt.show()
del sim_model

# ----- output -----
# Examples (one per language):
#
# [amharic / supports | exchanged NP]
#   Original (en): Women experience a higher burden than men because of being exposed to the use of unsafe cooking fuels (COPD) and malnutrition.
#   ALP (en):      Women experience reduced ability to find from disabilities because of being exposed to the use of unsafe cooking fuels ( COPD) and malnutrition.
#   Original (amh): ሴቶች ከወንዶች ይልቅ ደህንነታቸው ላልተጠበቀ የምግብ ማብሰያ ነዳጆች (ሲኦፒዲ) እና ልክ ላልሆነ አመጋገብ ተጋላጭ ናቸው።
#   ALP (amh):      ሴቶች ለአደጋ የተጋለጡ የምግብ ማብሰያ ነዳጅ (COPD) እና የምግብ እጥረት ተጋላጭ በመሆናቸው የአካል ጉዳተኛ በመሆናቸው የማግኘት አቅማቸው ቀንሷል።  [round-trip similarity = 0.88]
#
# [english / supports | exchanged PP]
#   Original (en): If I am bitten by ticks while playing outdoors, there is a potential risk of contracting tick-borne encephalitis, a serious viral infection transmitted through tick bites in certain endemic regions.
#   ALP (en):      If I am bitten in lung tissues while playing outdoors, there is a potential risk of contracting tick - borne phrenitis, a serious viral infection transmitted through tick bites in certain endemical regions.
#
# [hausa / supports | exchanged NP]
#   Original (en): Chagas disease evolves from an initial acute phase - frequently with no symptoms or few symptoms - to a chronic phase, during which as many as 30% of patients will develop severe cardiac conditions such as arrhythmias or heart failure.
#   ALP (en):      Chagas disease evolves from an initial acute phase - often with no symptoms or few symptoms - to a chronic stage, during which crowded places will develop severe cardiac conditions such as arrhythmias or heart failure.
#   Original (hau): Cutar Chagas sauyawa daga matakin farko mai tsanai - yawanci ba tare alamomi ba ko alamomi kaɗan ba - zuwa matakin tsananta ciwo, a lokacin da marasa lafiya da suka kai yawan kashi 30% za su fara samar da ciwon zuciya mai tsanani kamar arrhythmias ko kuma gazawar zuciya.
#   ALP (hau):      Cutar Chagas tana wucewa daga wani lokaci na farko - sau da yawa ba tare da bayyanar cututtuka ko alamomi kaɗan ba - zuwa wani lokaci na kullum, a lokacin da wuraren da mutane suke da yawa za su sami ciwon zuciya mai tsanani kamar rashin saurin jini ko rashin ciwon zuciya.  [round-trip similarity = 0.89]
#
# [igbo / supports | exchanged NP]
#   Original (en): Many women globally face violence, often from partners, revealing a widespread issue rooted in gender-based power imbalances
#   ALP (en):      The barriers globally face violence, often from partner, uncover a widespread issue rooted in gender - based power imbalances
#   Original (igb): Ọtụtụ ụmụnwanyị n'ụwa niile na-ezùte ihe-ike, nke na-esitekarị 
# n'aka ndị ha nà ha nà-èmekọrịta, nke na-egosi nsogbu zuru ebe niile, nke gbara mgbọrọgwụ n'ime enweghị nhàtanhà n'etiti ike nwoke na ike nwanyị.
#   ALP (igb):      Ihe mgbochi ndị a na-enwe n'ụwa nile bụ ime ihe ike, mgbe mgbe site n'aka ndị òtù ọlụlụ, na-ekpughe nsogbu juru ebe nile nke na-akpata enweghị nguzozi ike dabeere n'etiti nwoke na nwanyị  [round-trip similarity = 0.91]
#
# [oromo / supports | exchanged VP]
#   Original (en): Chlamydia, gonorrhoea, syphilis, and trichomoniasis are sexually transmitted infections that can typically be cured with effective single or multiple-dose antibiotics
#   ALP (en):      Chlamydia, gonorrhea, syphilis, and trichomoniasis be sexually transmitted infections that checking their skin daily for ticks
#   Original (oro): Chlamydia, gonorrhoea, syphilis, and trichomoniasis dhukkuboota saalqunnamtiin daddarban yoo ta’an, qoricha farra baakteeriyaawwan dooziin tokko ykn dachaa ta’een yaalamuu danda’u.
#   ALP (oro):      Chlamydia, gonorrhea, syphilis, fi trichomoniasis dhukkuboota saalqunnamtii wajjin wal qabatan kan ta'an si'a ta'u, dhukkuboonni saalqunnamtii saalqunnamtii wajjin wal qabatan guyyaa guyyaadhaan saalqunnamtii saalqunnamtii wajjin wal qabatan qabataniiru  [round-trip similarity = 0.75]
#
# [shona / supports | exchanged VP]
#   Original (en): Stigma surrounding mental health and suicide continues to discourage individuals from seeking help, leading to silent suffering.
#   ALP (en):      Stigma surrounding mental wellness and suicide continues to discourage individuals from should also have a good law sector, and security services, leading to silent suffering.
#   Original (sho): Kusemwa kwakapoteredza utano hwepfungwa nokuzviuraya kunopfuurira kuodza mwoyo vanhu kutsvaka betsero, kuchitungamirira kukutambura chinyararire.
#   ALP (sho):      Stigma yakakomberedza utano hwepfungwa uye kuzviuraya inoramba ichikurudzira vanhu kubva vanofanirawo kuva zvakanaka mutemo chikamu, uye kuchengeteka masevhisi, zvichitungamirira kunyarara kutambura.  [round-trip similarity = 0.87]
#
# [swahili / supports | exchanged VP]
#   Original (en): The WHO’s SAFE strategy combats trachoma through a comprehensive approach that includes medical treatment and preventive measures, aiming to break the cycle of infection and transmission.
#   ALP (en):      The WHO ’s SAFE strategy combats trachoma through a comprehensive approach that can impact a child ’s learning, growth, and future job chance, aiming to break the cycle of infection and transmission.
#   Original (swa): Kitengo cha usalama cha shirika la WHO linapambana na trakoma kupitia mbinu za kina zinazojumuisha matibabu ya dawa na hatua za kuepuka, ili kuvunja mzunguko wa maambukizi na usambaaji.
#   ALP (swa):      Mkakati wa WHO  SAFE hupambana na trachoma kupitia mbinu kamili ambayo inaweza kuathiri ujifunzaji, ukuaji, na nafasi za kazi za baadaye za mtoto, kwa lengo la kuvunja mzunguko wa maambukizo na maambukizo.  [round-trip similarity = 0.95]
#
# [twi / supports | exchanged NP]
#   Original (en): Infection with the Zika virus during pregnancy poses serious risks, causing microcephaly and other congenital abnormalities in the fetus/newborn, and leading to complications such as fetal loss, stillbirth, and preterm birth.
#   ALP (en):      Infection with the Zika virus during pregnancy poses serious risks, causing individuals with disabilities or chronic wellness conditions in the fetus / newborn, and leading to complications such as fetal loss, stillbirth, and preterm birth.
#   Original (twi): Nyarewa a ɛwɔ Zika virus mmoawa wɔ nyinsen berɛ mu ɛde nsunsuansoɔ kɛseɛ, na ɛde microcephaly adwene mu yareɛ ɛne kɔnjɛnital basabasaeɛ ɛwɔ awoɔ berɛ mu yareɛ, ɛna ɛdikan wɔ basabasaeɛ tesɛ awotwaa a wɔhwere, nyinsen ɛkɔanim nsɛeɛ, ɛne awoɔ a ɛba ntɛm.
#   ALP (twi):      Zika mmoawa a wonya wɔ nyinsɛn mu no de asiane a anibere wom ba, na ɛma nyinsɛnfo anaa nyinsɛn a enni mu a wɔwo wɔn no nya nyinsɛn, na ɛde ɔhaw bi te sɛ nyinsɛn, awo a wawu, ne awo a enni mu ba ba.  [round-trip similarity = 0.95]
#
# [wolof / supports | exchanged NP]
#   Original (en): Nine-hundred-and-seventy-million people were living with a mental disorder in 2019, of which anxiety and depression were the most common.
#   ALP (en):      Nine - hundred - and - seventy - million people be living with readiness for chemic events and emergencies in 2019, of which anxiety and depression were the most common.
#   Original (wol): Juróom-ñeenti téemeer ak juróom-ñetti fukki milioŋ ciy nit ñu ngi dundu ak feebaru xel ci atum 2019, ci ñoom jaaxle ak tiitaange ñoo ci gënoon bari.
#   ALP (wol):      Ñaari téeméer ak juróom ñaar fukk ak juróom-ñeent miliyoona nit ñoo doon dund ci wàll ci mbirum kemik yi ak mbir yu am coono ci atum 2019, te ci ñoom, ñaawlu ak depresi moo gën a bare.  [round-trip similarity = 0.76]
#
# [yoruba / supports | exchanged NP]
#   Original (en): Community based interventions include providing kids with day care as well as controlling access to water.
#   ALP (en):      Community based interventions include providing kids with day care as good as controlling All UVC and some 90 % of UVB radiation.
#   Original (yor): Ìdásí agbègbè pẹ̀lúu pípèsè ìtọ́jú ojoojúmọ́ fún àwọn ọmọ kékeré àti ìdári ànfàní sí omi.
#   ALP (yor):      Àwọn ìgbòkègbodò tó dá lórí ìgbòkègbodò àwọn aráàlú kan ní láti fún àwọn ọmọ ní ilé ìtọ́jú ọ̀sán tó dára bíi pé kí wọ́n máa ṣàkóso gbogbo ìmọ́lẹ̀ UVC àti nǹkan bí ìdá mọ́kàndínlọ́gọ́rùn-ún nínú ọgọ́rùn-ún ìmọ́lẹ̀ UVB.  [round-trip similarity = 0.86]
#
# [zulu / supports | exchanged PP]
#   Original (en): Tuberculosis (TB) is transmitted via air when an infected person coughs, sneezes, or spits, and the transmission requires a small number of germs to be inhaled.
#   ALP (en):      Tuberculosis ( TB) is transmitted of high income countries, and the transmission require a small number of germs to be inhale.
#   Original (zul): Isifo sofuba (TB) sidluliselwa ngomoya lapho umuntu othelelekile ekhwehlela, ethimula, noma ethimsela amathe, futhi ukusidlulisela kudinga ukuthi kuhogelwe inani elincane lamagciwane.
#   ALP (zul):      Isifo sofuba (i-TB) sidluliselwa emazweni anemali ephezulu, futhi ukudluliselwa kudinga inani elincane lamagciwane.  [round-trip similarity = 0.82]
#
# Languages without any ALP claim: none (all 11 languages augmented)
# Train: 7381 pairs + 7365 ALP pairs = 14746 (+99.8%). Test set unchanged.
# [figure saved: figures/02_ALP_80_20_fig01.png]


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
# [baseline] epoch 1/2: mean loss = 0.5365 (644s elapsed)
# [baseline] epoch 2/2: mean loss = 0.2856 (1285s elapsed)
# [baseline] training done: 7381 pairs, 1285s.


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
# [ALP] epoch 1/2: mean loss = 0.5012 (1286s elapsed)
# [ALP] epoch 2/2: mean loss = 0.2787 (2569s elapsed)
# [ALP] training done: 14746 pairs, 2569s.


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
comparison = compare(preds_baseline, preds_method, 'ALP')

# ----- output -----
# === BASELINE (original train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.968     0.957     0.962       627
#                refutes      0.742     0.783     0.762       627
#               supports      0.798     0.762     0.780       627
#
#               accuracy                          0.834      1881
#              macro avg      0.836     0.834     0.835      1881
#           weighted avg      0.836     0.834     0.835      1881
#
# [previous line repeated 1 more times]
# === ALP (original + augmented train) -- 20% test set (1881 pairs) ===
#                         precision    recall  f1-score   support
#
# Not_Enough_Information      0.977     0.947     0.962       627
#                refutes      0.767     0.772     0.769       627
#               supports      0.785     0.804     0.794       627
#
#               accuracy                          0.841      1881
#              macro avg      0.843     0.841     0.842      1881
#           weighted avg      0.843     0.841     0.842      1881
#
# [previous line repeated 1 more times]
# [figure saved: figures/02_ALP_80_20_fig02.png]
# === Overall comparison (20% test) ===
#           accuracy  macro_f1  f1_Not_Enough_Information  f1_refutes  \
# run                                                                   
# baseline    0.8341    0.8346                     0.9623      0.7618   
# ALP         0.8410    0.8419                     0.9619      0.7695   
#
#           f1_supports  
# run                    
# baseline       0.7798  
# ALP            0.7943  
# Macro-F1 difference (ALP - baseline): +0.0073 [95% CI by document: -0.0154; +0.0278] -> NOT significant at document level (18 test documents).
#
# === Macro-F1 per language (20% test) ===
#           macro_f1_baseline  macro_f1_ALP   delta
# language                                         
# amharic              0.8840        0.9009  0.0169
# english              0.9355        0.9242 -0.0113
# hausa                0.8713        0.9000  0.0287
# igbo                 0.7959        0.7977  0.0018
# oromo                0.8442        0.8320 -0.0122
# shona                0.7977        0.8280  0.0303
# swahili              0.9176        0.9055 -0.0121
# twi                  0.7835        0.7646 -0.0188
# wolof                0.7690        0.7871  0.0182
# yoruba               0.7468        0.7709  0.0241
# zulu                 0.8304        0.8487  0.0183
# [figure saved: figures/02_ALP_80_20_fig03.png]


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
# Files written to /kaggle/working/results_ALP:
#   - alp_augmentation.png
#   - alp_generated_claims_11_languages.csv
#   - confusion_matrices.png
#   - experiment_summary.json
#   - macro_f1_per_language.png
#   - overall_results_test20.csv
#   - per_language_results_test20.csv
#   - predictions_test20.csv
