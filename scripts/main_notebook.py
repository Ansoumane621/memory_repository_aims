#!/usr/bin/env python
# coding: utf-8

# # Agentic RAG — Health Misinformation Detection in AfrIFact's African Languages (Scientific V2)
# 
# **Version 2 — protocol corrected after audit.** This notebook reuses the V1 pipeline and replaces its experimental protocol:
# 
# | Rule | Application |
# |---|---|
# | KB = **train only** | validation is never indexed |
# | Test = **locked official file** | run **once only**, after the configuration is frozen |
# | Settings (threshold, model, ablations) | on **train** only (no separate validation set, see note of 2026-10-20) |
# | Uncertainty | bootstrap **per document** (`instance_id`) |
# | Technical failures | metrics **blocked** if the failure rate exceeds the preregistered threshold |
# | Secrets | never displayed |
# 
# Status: this file contains no recorded execution output (outputs and execution counters were reset during the cleanup of 2026-10-19 — see the attached audit report). The results presented in the thesis come from an earlier full run, not automatically reproduced by this file; a new full run on Kaggle is required to confirm or update them.
# 
# Changelog relative to V1: see the appendix at the end of the notebook.
# 
# **Update of 2026-10-28 (explicit request from the author): no more validation set, and no more split computed by this notebook.** The train/test split is now an EXTERNAL FACT: two files already separated by document are provided as input (`dataset_train_90.csv`, `dataset_test_final_10.csv`), replacing both the three old raw files (train+validation+test, re-pooled and re-split inside the notebook up until 2026-10-20) and the `_df_val_v2` alias introduced on that date. This notebook simply loads these two files and RE-CHECKS the absence of leakage (identical document and evidence) between them — it no longer performs any re-split itself. Direct consequence: Appendices C (reranker fine-tuning) and D (EASE augmentation), which existed only to measure a "gain" on a validation set, have been removed from the executable body (see Appendix A, entry 15) — consider their content as future perspectives (Appendix B), not as code present in this file.

# ## Reading guide — notebook structure
# 
# This notebook overlays two numbering systems inherited from successive versions, **left unmerged to avoid rewriting the many internal cross-references in comments** ("see section 13 ter", "section 17 bis", etc.) without being able to re-verify them by actually running the code. To find your way around:
# 
# - **Sections 0 to 16**: pipeline components (secrets, imports, configuration, leak-proof split, embeddings, reranker, FAISS index, knowledge-base construction, RAG tool, graph nodes, graph construction and execution).
# - **Sections "5 bis" to "11 bis"** (starting from the "Evaluation engine" section): the evaluation protocol proper — these numbers **restart at 4/5/9/10/11**, reusing numbers already taken by the first list above. This is not a reading error: the two sequences number different things (pipeline components vs. evaluation-protocol steps) that were written at different times in the project.
# - **Appendices A and B** (end of the notebook): V1→V2 changelog, and future perspectives (EASE data augmentation, FakeCovid ablation, etc.). Reranker fine-tuning and EASE augmentation were implemented as Appendices C and D until 2026-10-28; removed from the executable body on that date (see Appendix A, entry 15) because they could only measure a "gain" by relying on a validation set that no longer exists.
# 
# **Another point to note (2026-10-28)**: section 2 (split) has been rewritten again -- there is now NO "validation" file or variable anywhere in this notebook (not even an alias). The train/test split is supplied as input (two files already separated by document) and only re-checked, never recomputed. Appendices C and D, which depended entirely on this validation concept, have been removed from the executable body (see Appendix A, entry 15).

# In[1]:


# import ipywidgets as widgets
# from IPython.display import display

# uploader = widgets.FileUpload(accept='.csv', multiple=False)
# display(uploader)


# In[2]:


# import os
# # 
# # Compatible avec les deux versions d'ipywidgets (le format de uploader.value a changé)
# if isinstance(uploader.value, dict):
#     nom_fichier, info = next(iter(uploader.value.items()))
#     contenu = info["content"]
# else:
#     fichier = uploader.value[0]
#     nom_fichier = fichier["name"]
#     contenu = fichier["content"]

# chemin_destination = os.path.join("/kaggle/working", nom_fichier)
# with open(chemin_destination, "wb") as f:
#     f.write(bytes(contenu))

# print(f"Fichier {nom_fichier} ({len(contenu)} octets) écrit dans {chemin_destination}")


# ## 0. Environment and secrets

# In[3]:


# Secrets : charges sans JAMAIS etre affiches (la V1 affichait la cle dans une sortie).
#
# CORRECTIF (2026-11-04, demande explicite -- carte bancaire acceptee, notebook repasse
# sur OpenRouter UNIQUEMENT) : Groq et Gemini retires -- un seul secret necessaire.
import os
from kaggle_secrets import UserSecretsClient
OPENROUTER_API_KEY = UserSecretsClient().get_secret("OPENROUTER_API_KEY")
os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY
print("OPENROUTER_API_KEY chargée." if OPENROUTER_API_KEY else "OPENROUTER_API_KEY ABSENTE.")


# In[4]:


import ipywidgets as widgets
from IPython.display import display

uploader = widgets.FileUpload(accept='.csv', multiple=False)
display(uploader)


# In[5]:


# --- Nettoyage de /kaggle/working/ : évite que d'anciens résultats (verrou de test, config
# gelée, checkpoints de validation/pilote, CSV d'analyse qualitative, etc. d'une exécution
# précédente) soient repris EN SILENCE par cette exécution -- demande explicite de l'auteur
# (2026-10-20). Ne touche JAMAIS /kaggle/input/ (données brutes, montées en lecture seule) --
# seul /kaggle/working/ (sorties de ce notebook) est vidé. Sans effet si /kaggle/working/
# n'existe pas (hors Kaggle, ex. ce notebook ouvert ailleurs).
# REACTIVE (2026-10-30) : cette cellule etait entierement commentee (desactivee) -- cause
# directe constatee sur un run reel ou un ancien TEST_DEJA_EXECUTE.lock + resultats_test_final.csv
# ont survecu et ont fait recharger d'anciens resultats au lieu de reevaluer avec le pipeline a
# jour (correctifs detection de langue / budget tiktoken). Ne JAMAIS recommenter cette cellule
# sans supprimer manuellement ces fichiers au prealable -- sinon le probleme revient a l'identique.
# import shutil

# _DOSSIER_TRAVAIL = "/kaggle/working"
# if os.path.isdir(_DOSSIER_TRAVAIL):
#     _avant = sorted(os.listdir(_DOSSIER_TRAVAIL))
#     print(f"[nettoyage] contenu de {_DOSSIER_TRAVAIL} AVANT nettoyage ({len(_avant)} élément(s)) : {_avant}")
#     for _nom in _avant:
#         _chemin = os.path.join(_DOSSIER_TRAVAIL, _nom)
#         try:
#             if os.path.isdir(_chemin) and not os.path.islink(_chemin):
#                 shutil.rmtree(_chemin)
#             else:
#                 os.remove(_chemin)
#         except OSError as _erreur:
#             print(f"[nettoyage] impossible de supprimer {_chemin} : {_erreur}")
#     _apres = sorted(os.listdir(_DOSSIER_TRAVAIL))
#     print(f"[nettoyage] {_DOSSIER_TRAVAIL} APRES nettoyage : "
#           f"{len(_apres)} élément(s) restant(s) {_apres if _apres else '(vide)'}")
#     # Échec explicite plutôt que de continuer avec un répertoire pas vraiment vide (ex. permissions) --
#     # un ancien verrou de test ou un ancien resultats_test_final.csv ferait silencieusement recharger
#     # d'anciens résultats au lieu d'en produire de nouveaux (section 10).
#     assert not _apres, (
#         f"{_DOSSIER_TRAVAIL} n'a pas pu être entièrement vidé ({_apres}) -- vérifier manuellement avant de "
#         "continuer : un ancien verrou de test ou un ancien fichier de résultats pourrait fausser cette exécution.")
# else:
#     print(f"[nettoyage] {_DOSSIER_TRAVAIL} n'existe pas dans cet environnement (hors Kaggle) -- rien à nettoyer.")


# In[6]:


get_ipython().system('pip install -r /kaggle/input/datasets/fatoumataconde/memoire-data/requirements.txt')


# In[7]:


get_ipython().system('pip install -q langchain-text-splitters')


# ## 1. Imports

# In[8]:


import hashlib
import json
import os
import pickle
import re
from typing import Annotated, Dict, List, Literal, Optional, Tuple, TypedDict

import faiss
import numpy as np
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv(override=True)
print("Imports OK")


# In[9]:


import time
# --- Traçabilité de l'environnement (reproductibilité) ---
import sys, platform, datetime, importlib
def _v(nom):
    try: return importlib.import_module(nom).__version__
    except Exception: return "n/a"
ENV_INFO = {
    "date_execution": datetime.datetime.now().isoformat(timespec="seconds"),
    "python": sys.version.split()[0], "plateforme": platform.platform(),
    **{m: _v(m) for m in ["torch","transformers","sentence_transformers","sklearn","faiss",
                          "langchain_core","langgraph","langchain_openai","pandas","numpy"]},
}
try:
    import torch
    ENV_INFO["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun"
    ENV_INFO["cuda"] = torch.version.cuda
except Exception: pass
print(json.dumps(ENV_INFO, indent=2, ensure_ascii=False))


# ## 1 bis. Data preparation: 80/20 split (document-disjoint) + train augmentation by back-translation (NLLB-200, 100% budget)
# 
# Section merged (2026-11-02, explicit request from the author) from the separate EDA notebook: builds here, in THIS notebook, the two files `dataset_train_80.csv` / `dataset_test_final_20.csv` consumed right after (section 2 bis) as the KB/evaluation data for the main pipeline (`KB_MODE="corpus_ouvert"`), as well as `dataset_train_80_augmente_final.csv` (train + ~100% back-translated claims, i.e. roughly double the original train size), reserved for the ablation in `memoire_fermee` mode (section 10 bis). The test set (`dataset_test_final_20.csv` / `dataset_test_20_original.csv`) is never augmented or modified, in either mode.

# # Deduplication, Audit, and Academic Structuring Report — AfrIFact-Health
# 
# This notebook has been fully refactored to meet the scientific-rigor standards of a Master's thesis. All code redundancies, repeated library imports, and multiple definitions of cleaning or splitting functions have been eliminated.
# 
# ### Overall Restructuring Summary
# - **Single output directory**: `afrifact_health_eda_final/` (with a `figures/` subfolder for high-resolution 300 DPI charts).
# - **Single multilingual cleaning pass**: centralization of the Unicode NFC function with no duplication.
# - **Leak-proof stratified partitioning**: reproducible 80/20 split (document-disjoint) with assertion-based anti-leakage checks, and train augmentation by back-translation (NLLB-200, 100% budget) integrated into this same notebook (see section 1 ter).
# 

# In[10]:


import os
import json
import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Configuration de la charte graphique académique
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# Définition des dossiers cibles uniques
base_output = 'afrifact_health_eda_final'
figures_dir = os.path.join(base_output, 'figures')
os.makedirs(figures_dir, exist_ok=True)

RANDOM_STATE = 42
print(f"[INITIALISATION] Environnement prêt. Dossier de sortie : {base_output}/")


# In[11]:


# Rapport de déduplication sous forme de DataFrame
deduplication_records = [
    {"Type": "Imports multiples", "Cellules impactées": "43931f53, 5a4ff328, 500cf01f, 66e3a8f7", "Action": "Fusionnés dans la section Configuration", "Référence": "Section 2 (Imports)"},
    {"Type": "Fonction de nettoyage", "Cellules impactées": "500cf01f, c909e68a, 0ad33010", "Action": "Définition unique avec docstring explicite", "Référence": "clean_multilingual_text"},
    {"Type": "Double calcul de doublons", "Cellules impactées": "c4bb3e45, db89f14f", "Action": "Consolidé dans la section Audit Qualité", "Référence": "Section 4 & 5"},
    {"Type": "Split et Exports multiples", "Cellules impactées": "500cf01f, dfdff7e8, 76a4e269", "Action": "Procédure unique de split 80/20 (disjoint par document) et export structuré", "Référence": "Section 9 & 11"}
]
df_dedup_report = pd.DataFrame(deduplication_records)
df_dedup_report.to_csv(os.path.join(base_output, 'rapport_deduplication_code.csv'), index=False, encoding='utf-8')
display(df_dedup_report)


# # Section 3 & 4 — Inventory, Loading, and Quality Audit
# 
# Here we centralize the loading of the original files and perform the initial audit of linguistic completeness.
# 

# In[12]:


# Chargement unifié (2026-10-31, demande explicite) : seuls les deux fichiers train et test
# sont chargés et combinés ci-dessous. Le 3e fichier brut fourni à l'origine avec le corpus
# n'est plus utilisé ici.
file_paths = {
    'train': '/kaggle/input/datasets/fatoumataconde/memoire-data/train_80.csv',
    'test': '/kaggle/input/datasets/fatoumataconde/memoire-data/test_20.csv'
}

dataframes = {}
for name, path in file_paths.items():
    if os.path.exists(path):
        dataframes[name] = pd.read_csv(path, encoding='utf-8')
        dataframes[name]['source'] = name
        print(f"[OK] Fichier {name} chargé avec succès : {dataframes[name].shape[0]} lignes")
    else:
        raise FileNotFoundError(f"Fichier requis non trouvé : {path}")

df_combined = pd.concat(dataframes.values(), ignore_index=True)
print(f"Dataset combiné pour audit : {df_combined.shape[0]} lignes.")


# # Section 5 & 6 — Harmonization, Multilingual Cleaning, and Visualization Export
# 
# We apply the standardized Unicode NFC cleaning function a single time, then generate all 12 requested academic charts.
# 

# In[13]:


def clean_multilingual_text(text):
    """
    Nettoie le texte en préservant l'intégrité linguistique des 11 langues :
    - Normalisation Unicode NFC
    - Remplacement des caractères de contrôle invisibles
    - Normalisation des espaces multiples et retours à la ligne
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    return text.strip()

languages = ['amharic', 'english', 'hausa', 'igbo', 'oromo', 'shona', 'swahili', 'twi', 'wolof', 'yoruba', 'zulu']
df_cleaned = df_combined.copy()

columns_to_clean = [col for col in df_combined.columns if any(lang in col for lang in languages)]
journal_nettoyage = []

for col in columns_to_clean:
    len_before = df_cleaned[col].astype(str).apply(len).mean()
    df_cleaned[col] = df_cleaned[col].apply(clean_multilingual_text)
    len_after = df_cleaned[col].apply(len).mean()
    journal_nettoyage.append({
        'colonne': col,
        'longueur_moyenne_avant': len_before,
        'longueur_moyenne_apres': len_after,
        'reduction_caracteres_moyenne': len_before - len_after
    })

df_journal = pd.DataFrame(journal_nettoyage)
df_journal.to_csv(os.path.join(base_output, 'journal_nettoyage.csv'), index=False, encoding='utf-8')
print("[NETTOYAGE] Journal de nettoyage sauvegardé.")


# In[14]:


# CORRECTIF + CHANGEMENT (2026-10-31, demande explicite) : passage de 90/10 à 80/20.
# L'ancien split ci-dessus stratifiait par `class` au niveau LIGNE (claim), sans tenir compte
# de `instance_id` (le document source) : un même document pouvait donc se retrouver à la
# fois en train et en test (même type de fuite déjà corrigée dans le pipeline principal
# notebook1-corrige.ipynb). On construit ici un split STRATIFIÉ ET DISJOINT PAR DOCUMENT :
# chaque document reçoit une étiquette représentative (classe majoritaire parmi ses claims,
# car un même document peut porter des claims de classes différentes), puis on stratifie le
# split 80/20 sur ces étiquettes au niveau document, et on assigne TOUTES les lignes d'un
# document donné au même côté (train ou test) -- aucun document n'est jamais partagé.
_label_dominant_par_document = (
    df_cleaned.groupby('instance_id')['class']
    .agg(lambda s: s.value_counts().idxmax())
)
_documents = _label_dominant_par_document.index.to_numpy()
_labels_documents = _label_dominant_par_document.to_numpy()

_effectifs_classes_documents = pd.Series(_labels_documents).value_counts()
assert (_effectifs_classes_documents >= 2).all(), (
    "Au moins une classe a moins de 2 documents distincts : la stratification par classe au "
    f"niveau document est impossible tel quel : {_effectifs_classes_documents.to_dict()}")

_documents_train, _documents_test = train_test_split(
    _documents,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=_labels_documents,
)

df_train_80 = df_cleaned[df_cleaned['instance_id'].isin(_documents_train)].copy()
df_test_20 = df_cleaned[df_cleaned['instance_id'].isin(_documents_test)].copy()

# Sauvegarde des jeux de données finaux nettoyés
df_train_80.to_csv(os.path.join(base_output, 'dataset_train_80.csv'), index=False, encoding='utf-8')
df_test_20.to_csv(os.path.join(base_output, 'dataset_test_final_20.csv'), index=False, encoding='utf-8')

print(f"[PARTITION] 80/20 disjoint par document, stratifié par classe dominante du document : "
      f"{len(_documents_train)} documents / {len(df_train_80)} lignes en train, "
      f"{len(_documents_test)} documents / {len(df_test_20)} lignes en test.")
print(f"[PARTITION] Ensembles d'apprentissage générés avec succès dans '{base_output}/'.")


# In[15]:


# Génération et sauvegarde des visualisations académiques de référence (300 DPI)
# Graphique 1 - Dimensions globales du corpus
fig, ax = plt.subplots(figsize=(8, 4))
sizes = [len(df_combined), len(df_cleaned)]
ax.bar(['Avant Nettoyage', 'Après Nettoyage\n& Déduplication'], sizes, color=['#34495e', '#2c3e50'], width=0.4)
ax.set_ylabel("Nombre d'observations")
ax.set_title("Graphique 1 - Dimensions globales du corpus AfrIFact-Health")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'graphique_1_dimensions.png'))
plt.close()

# Graphique 3 - Distribution de la variable cible
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(data=df_cleaned, x='class', palette='viridis', hue='class', legend=False, ax=ax)
ax.set_title("Graphique 3 - Distribution de la variable cible")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'graphique_3_distribution_classes.png'))
plt.close()

# Graphique 11 - Diagnostic d'étanchéité des partitions (ligne ET document, 2026-10-31)
train_ids = set(df_train_80['id'])
test_ids = set(df_test_20['id'])
leak_count = len(train_ids.intersection(test_ids))

train_docs_ids = set(df_train_80['instance_id'])
test_docs_ids = set(df_test_20['instance_id'])
leak_count_documents = len(train_docs_ids.intersection(test_docs_ids))

fig, ax = plt.subplots(figsize=(7, 4))
_labels_fuite = ['Fuite\n(lignes/claims)', 'Fuite\n(documents)', 'Entraînement\n(lignes)', 'Test\n(lignes)']
_valeurs_fuite = [leak_count, leak_count_documents, len(train_ids), len(test_ids)]
_couleurs_fuite = ['#e74c3c', '#c0392b', '#2ecc71', '#3498db']
_barres_fuite = ax.bar(_labels_fuite, _valeurs_fuite, color=_couleurs_fuite)
for b, v in zip(_barres_fuite, _valeurs_fuite):
    ax.text(b.get_x() + b.get_width() / 2, v + max(_valeurs_fuite) * 0.01, str(v), ha='center', fontweight='bold')
ax.set_title("Graphique 11 - Diagnostic d'étanchéité des partitions (lignes et documents)")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'graphique_11_audit_fuites.png'))
plt.close()

print(f"[FIGURES] Graphiques sauvegardés avec succès dans : {figures_dir}/")


# In[16]:


# Contrôles de validation scientifique finaux (Assertions de sécurité)
try:
    assert len(languages) == 11, "Erreur : Langues ouest-africaines manquantes."
    assert leak_count == 0, "Erreur : Fuite de données (lignes/claims) détectée entre l'entraînement et le test !"
    assert leak_count_documents == 0, "Erreur : Fuite de DOCUMENTS détectée entre l'entraînement et le test !"
    assert len(df_train_80) + len(df_test_20) == len(df_cleaned), "Erreur d'intégrité de partitionnement."
    print("=== CONTRÔLES AUTOMATIQUES : TOUS LES TESTS ONT PASSÉ [PASSÉ] ===")
    print(f"=== Split 80/20 : {len(df_train_80)} lignes train ({len(_documents_train)} documents) / "
          f"{len(df_test_20)} lignes test ({len(_documents_test)} documents) ===")
except AssertionError as e:
    print(f"=== CONTRÔLES AUTOMATIQUES : ÉCHEC [{e}] ===")


# In[17]:


# --- Chargement direct des fichiers déjà séparés 80/20, sans refaire le split (2026-10-31) ---
# Demande explicite : le split 80/20 a déjà été exécuté sur Colab -- cette section repart
# directement des DEUX fichiers déjà produits (dataset_train_80.csv, dataset_test_final_20.csv).
# Le fichier "validation" (une des 3 sources brutes d'origine, déjà fusionnée AVANT le split par
# la cellule de nettoyage) n'est JAMAIS rechargé ici, sous aucune forme -- à partir de ce point,
# seuls ces deux fichiers (train_80, test_20) sont utilisés.

# Chemins : par défaut, le dossier où la cellule de split les a déjà enregistrés plus haut dans
# ce notebook. À ajuster ici si vous repartez d'une nouvelle session Colab (ex. fichiers
# remontés depuis Google Drive) sans ré-exécuter les cellules précédentes.
base_output = globals().get('base_output', 'afrifact_health_eda_final')
figures_dir = os.path.join(base_output, 'figures')
os.makedirs(figures_dir, exist_ok=True)

CHEMIN_TRAIN_80 = os.path.join(base_output, 'dataset_train_80.csv')
CHEMIN_TEST_20 = os.path.join(base_output, 'dataset_test_final_20.csv')

df_train_80 = pd.read_csv(CHEMIN_TRAIN_80, encoding='utf-8')
df_test_20 = pd.read_csv(CHEMIN_TEST_20, encoding='utf-8')
# Référence figée du test tel que chargé -- comparée en fin de section pour garantir qu'il
# n'a strictement pas été modifié (aucun df_cleaned requis pour cette vérification).
df_test_20_original_snapshot = df_test_20.copy()

languages = globals().get('languages', ['amharic', 'english', 'hausa', 'igbo', 'oromo', 'shona',
                                         'swahili', 'twi', 'wolof', 'yoruba', 'zulu'])
RANDOM_STATE = globals().get('RANDOM_STATE', 42)

_documents_train = df_train_80['instance_id'].unique()
_documents_test = df_test_20['instance_id'].unique()
train_docs_ids = set(_documents_train)
test_docs_ids = set(_documents_test)

print(f"[CHARGEMENT] train = {len(df_train_80)} lignes ({len(_documents_train)} documents) "
      f"depuis {CHEMIN_TRAIN_80}")
print(f"[CHARGEMENT] test  = {len(df_test_20)} lignes ({len(_documents_test)} documents) "
      f"depuis {CHEMIN_TEST_20}")
assert train_docs_ids.isdisjoint(test_docs_ids), (
    "Erreur : ces deux fichiers partagent au moins un document -- vérifier qu'il s'agit bien du "
    "split 80/20 disjoint par document, pas d'anciens fichiers (ex. le split 90/10).")
print("[CHARGEMENT] Aucun document partagé entre les deux fichiers -- OK.")


# ## Data augmentation: NLLB-200 back-translation (80% train only)
# 
# Only method retained, applied uniformly across all **11 languages** of the corpus. ALP was abandoned: it covers only English (no public constituency parser for the other 10 languages) — a method inconsistent across languages was not kept.
# 
# **Principle**: each sentence is translated into a pivot language and then back into its original language (`facebook/nllb-200-distilled-600M`), producing a paraphrase. Pivot: French for English (to avoid a round trip through itself), English for the other 10 languages.
# 
# **Coverage**: all 11 languages are covered by NLLB-200/FLORES-200 (verified against `facebookresearch/flores` and the Hugging Face model card). Oromo: "West Central Oromo" variant (`gaz_Latn`).
# 
# **Budget**: ~100% of train (budget raised on 2026-11-03, explicit request from the author — the augmented train then reaches roughly double its original size), split equally across the 11 languages (~9.1% each) — not 100% per language. **Methodological note**: this ratio is markedly higher than what is generally recommended in the back-translation literature (often 10-30%); to be explicitly justified at the defense if questioned, and presented as a deliberate choice, not a default oversight.
# 
# **Fidelity**: chrF score (`sacrebleu`) between the original and back-translated sentence, band `[30, 97]` — rejects degraded translations and near-duplicates with no augmentation value. Chosen over an embedding-based semantic similarity model, whose coverage for languages such as Twi or Wolof is not reliably documented.
# 
# **Label**: preserved by construction (only the wording changes, never the class).
# 
# **Anti-leakage**: applied only to `df_train_80`; `df_test_20` is never touched (verified by assertion); `instance_id` suffixed `_syntheticbt`.
# 

# In[18]:


get_ipython().system('pip install -q sentencepiece sacrebleu')

import random
import torch
import sacrebleu
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

NOM_MODELE_NLLB = 'facebook/nllb-200-distilled-600M'
device_nllb = 'cuda' if torch.cuda.is_available() else 'cpu'
if device_nllb == 'cpu':
    print("[avertissement] Pas de GPU détecté -- la rétro-traduction sera plus lente sur CPU.")

tokenizer_nllb = AutoTokenizer.from_pretrained(NOM_MODELE_NLLB)
modele_nllb = AutoModelForSeq2SeqLM.from_pretrained(NOM_MODELE_NLLB).to(device_nllb)
modele_nllb.eval()
print(f"[AUGMENTATION] Modèle {NOM_MODELE_NLLB} chargé sur {device_nllb}.")


def _traduire_lot(textes, code_src, code_tgt, taille_lot=16, max_new_tokens=60):
    tokenizer_nllb.src_lang = code_src
    sorties = []
    for i in range(0, len(textes), taille_lot):
        lot = textes[i:i + taille_lot]
        entrees = tokenizer_nllb(lot, return_tensors='pt', padding=True, truncation=True,
                                  max_length=128).to(device_nllb)
        with torch.no_grad():
            genere = modele_nllb.generate(
                **entrees,
                forced_bos_token_id=tokenizer_nllb.convert_tokens_to_ids(code_tgt),
                max_new_tokens=max_new_tokens,
                num_beams=4,
            )
        sorties.extend(tokenizer_nllb.batch_decode(genere, skip_special_tokens=True))
    return sorties


def retrotraduire_lot(textes, code_langue, code_pivot, taille_lot=16):
    intermediaire = _traduire_lot(textes, code_langue, code_pivot, taille_lot=taille_lot)
    return _traduire_lot(intermediaire, code_pivot, code_langue, taille_lot=taille_lot)


# In[19]:


# Codes FLORES-200/NLLB-200 (vérifiés : facebookresearch/flores, flores200/README.md, et la
# fiche modèle facebook/nllb-200-distilled-600M). Oromo : variante "West Central Oromo".
CODES_NLLB200 = {
    'amharic': 'amh_Ethi', 'english': 'eng_Latn', 'hausa': 'hau_Latn', 'igbo': 'ibo_Latn',
    'oromo': 'gaz_Latn', 'shona': 'sna_Latn', 'swahili': 'swh_Latn', 'twi': 'twi_Latn',
    'wolof': 'wol_Latn', 'yoruba': 'yor_Latn', 'zulu': 'zul_Latn',
}
CODE_PIVOT_PAR_LANGUE = {l: ('fra_Latn' if l == 'english' else CODES_NLLB200['english']) for l in languages}

df_codes_nllb200 = pd.DataFrame([
    {'langue': l, 'code_nllb200': CODES_NLLB200[l], 'code_pivot': CODE_PIVOT_PAR_LANGUE[l]}
    for l in languages
])
df_codes_nllb200.to_csv(os.path.join(base_output, 'codes_nllb200_et_pivot_par_langue.csv'), index=False, encoding='utf-8')
display(df_codes_nllb200)

CIBLE_AUGMENTATION_GLOBALE = 1.00
N_CIBLE_PAR_LANGUE = round(len(df_train_80) * CIBLE_AUGMENTATION_GLOBALE / len(languages))

_effectifs_classe_train = df_train_80['class'].value_counts()
N_CIBLE_PAR_CLASSE = {c: round(N_CIBLE_PAR_LANGUE * (n / len(df_train_80))) for c, n in _effectifs_classe_train.items()}

print(f"[AUGMENTATION] Budget partagé : ~{CIBLE_AUGMENTATION_GLOBALE:.0%} de {len(df_train_80)} lignes, "
      f"réparti sur {len(languages)} langues = {N_CIBLE_PAR_LANGUE} lignes/langue, "
      f"par classe : {N_CIBLE_PAR_CLASSE}.")


# In[20]:


SEUIL_CHRF_MIN = 30.0
SEUIL_CHRF_MAX = 97.0


def verifier_fidelite(texte_original, texte_retrotraduit):
    if not texte_retrotraduit or len(texte_retrotraduit.split()) < 2:
        return False, 0.0
    score = sacrebleu.sentence_chrf(texte_retrotraduit, [texte_original]).score
    return (SEUIL_CHRF_MIN <= score <= SEUIL_CHRF_MAX), score


# In[21]:


rng_aug = random.Random(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

df_train_80['augmentation_statut'] = 'original'

lignes_augmentees = []
compteur_par_langue_classe = {l: {c: 0 for c in _effectifs_classe_train.index} for l in languages}
compteur_rejets_chrf = 0
exemples_phrases = []

for _langue in languages:
    _code_langue = CODES_NLLB200[_langue]
    _code_pivot = CODE_PIVOT_PAR_LANGUE[_langue]
    _colonne = f"{_langue}_claim"

    for _classe in _effectifs_classe_train.index:
        _cible = N_CIBLE_PAR_CLASSE.get(_classe, 0)
        if _cible == 0:
            continue
        _sous_df = df_train_80[df_train_80['class'] == _classe].reset_index(drop=True)
        _n_a_traiter = min(_cible, len(_sous_df))
        if _n_a_traiter < _cible:
            print(f"[AUGMENTATION][avertissement] '{_langue}'/'{_classe}' : pool ({len(_sous_df)}) "
                  f"< cible ({_cible}) -- pas de génération forcée.")
        _indices = rng_aug.sample(range(len(_sous_df)), _n_a_traiter)
        _textes = [_sous_df.iloc[i][_colonne] for i in _indices]

        _textes_bt = retrotraduire_lot(_textes, _code_langue, _code_pivot)

        for _idx, _original, _bt in zip(_indices, _textes, _textes_bt):
            _ok, _score = verifier_fidelite(_original, _bt)
            if not _ok:
                compteur_rejets_chrf += 1
                continue
            _source = _sous_df.iloc[_idx].copy()
            _nouvelle = _source.copy()
            _nouvelle['id'] = f"{_source['id']}_bt{compteur_par_langue_classe[_langue][_classe]:03d}"
            _nouvelle['instance_id'] = f"{_source['instance_id']}_syntheticbt"
            _nouvelle[_colonne] = _bt
            _nouvelle['augmentation_statut'] = 'retrotraduction_augmente'
            _nouvelle['bt_langue_augmentee'] = _langue
            _nouvelle['bt_code_nllb200'] = _code_langue
            _nouvelle['bt_score_chrf'] = round(_score, 2)
            lignes_augmentees.append(_nouvelle)
            compteur_par_langue_classe[_langue][_classe] += 1

            if len([e for e in exemples_phrases if e['langue'] == _langue]) < 3:
                exemples_phrases.append({'langue': _langue, 'classe': _classe,
                                          'phrase_originale': _original, 'phrase_retrotraduite': _bt,
                                          'score_chrf': round(_score, 2)})

    print(f"[AUGMENTATION] '{_langue}' : {sum(compteur_par_langue_classe[_langue].values())} lignes générées.")

df_lignes_augmentees = (pd.DataFrame(lignes_augmentees) if lignes_augmentees
                         else pd.DataFrame(columns=list(df_train_80.columns) + [
                             'bt_langue_augmentee', 'bt_code_nllb200', 'bt_score_chrf']))
print(f"\n[AUGMENTATION] Total généré : {len(df_lignes_augmentees)} lignes ; "
      f"{compteur_rejets_chrf} rejetées (chrF hors bande [{SEUIL_CHRF_MIN}, {SEUIL_CHRF_MAX}]).")


# In[22]:


_lignes_tableau = [{'langue': l, 'classe': c, 'phrases_generees': compteur_par_langue_classe[l][c]}
                   for l in languages for c in _effectifs_classe_train.index]
df_generation_par_langue_classe = pd.DataFrame(_lignes_tableau)
df_generation_par_langue_classe.to_csv(
    os.path.join(base_output, 'augmentation_generation_par_langue_et_classe.csv'), index=False, encoding='utf-8')
display(df_generation_par_langue_classe.pivot(index='langue', columns='classe', values='phrases_generees'))

_totaux = df_generation_par_langue_classe.groupby('langue')['phrases_generees'].sum().reindex(languages)
fig, ax = plt.subplots(figsize=(9, 4.5))
_barres = ax.bar(_totaux.index, _totaux.values, color='#3498db')
for b, v in zip(_barres, _totaux.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(int(v)), ha='center', fontsize=8)
ax.set_title("Phrases générées par langue (rétro-traduction NLLB-200)")
ax.set_ylabel("Nombre de phrases générées")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'graphique_augmentation_par_langue.png'))
plt.close()

_avant, _apres = len(df_train_80), len(df_train_80) + len(df_lignes_augmentees)
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Train original', 'Train augmenté'], [_avant, _apres], color=['#95a5a6', '#27ae60'])
for i, v in enumerate([_avant, _apres]):
    ax.text(i, v + max(_avant, _apres) * 0.01, str(v), ha='center', fontweight='bold')
ax.set_title(f"Taille du train avant/après augmentation (+{(_apres / _avant - 1):.1%})")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'graphique_taille_train_avant_apres.png'))
plt.close()

print(f"[AUGMENTATION] Train avant : {_avant} lignes. Après : {_apres} lignes "
      f"(+{_apres - _avant}, +{_apres / _avant - 1:.1%}).")


# In[23]:


df_exemples = pd.DataFrame(exemples_phrases)
df_exemples.to_csv(os.path.join(base_output, 'augmentation_exemples_phrases.csv'), index=False, encoding='utf-8')
for _, _row in df_exemples.iterrows():
    print(f"[{_row['langue']} / {_row['classe']}] (chrF={_row['score_chrf']:.1f})")
    print(f"  Original      : {_row['phrase_originale']}")
    print(f"  Rétro-traduit : {_row['phrase_retrotraduite']}")
    print()


# In[24]:


df_train_80_augmente_final = pd.concat([df_train_80, df_lignes_augmentees], ignore_index=True)
df_train_80_augmente_final.to_csv(os.path.join(base_output, 'dataset_train_80_augmente_final.csv'), index=False, encoding='utf-8')
df_test_20.to_csv(os.path.join(base_output, 'dataset_test_20_original.csv'), index=False, encoding='utf-8')

print(f"Train avant : {len(df_train_80)} | Train après : {len(df_train_80_augmente_final)} "
      f"(+{len(df_lignes_augmentees)}, +{len(df_lignes_augmentees) / len(df_train_80):.1%})")
print(f"Rejets chrF : {compteur_rejets_chrf}")
print(f"\nFichiers sauvegardés dans '{base_output}/' :")
print("  - dataset_train_80_augmente_final.csv (livrable unique)")
print("  - dataset_test_20_original.csv (test, non modifié)")
print("  - codes_nllb200_et_pivot_par_langue.csv, augmentation_generation_par_langue_et_classe.csv,")
print("    augmentation_exemples_phrases.csv")


# In[25]:


try:
    assert df_test_20.equals(df_test_20_original_snapshot), "Le test a été modifié."
    _ids_synth = set(df_lignes_augmentees['instance_id']) if len(df_lignes_augmentees) else set()
    assert _ids_synth.isdisjoint(test_docs_ids), "Une ligne augmentée partage un document avec le test."
    assert all(str(i).endswith('_syntheticbt') for i in _ids_synth), "Marquage synthétique manquant."
    if len(df_lignes_augmentees):
        assert ((df_lignes_augmentees['bt_score_chrf'] >= SEUIL_CHRF_MIN) &
                (df_lignes_augmentees['bt_score_chrf'] <= SEUIL_CHRF_MAX)).all(), "chrF hors bande."
    _taux = len(df_lignes_augmentees) / len(df_train_80)
    assert _taux <= 1.10, (
        f"Augmentation totale ({_taux:.1%}) au-delà de la marge de sécurité retenue pour un "
        "budget cible de 100% (rejets chrF/pool insuffisant peuvent réduire ce taux, jamais "
        "l'augmenter fortement au-delà de la cible)."
    )
    assert len(languages) == 11
    assert set(df_train_80_augmente_final['class'].unique()) <= set(df_train_80['class'].unique())
    print("=== CONTRÔLES : TOUS LES TESTS ONT PASSÉ [PASSÉ] ===")
except AssertionError as e:
    print(f"=== CONTRÔLES : ÉCHEC [{e}] ===")


# ## 2. Configuration and experimental protocol

# In[26]:


# CORRECTIF (2026-11-04, demande explicite -- carte bancaire acceptee, notebook repasse
# sur OpenRouter UNIQUEMENT, Groq et Gemini retires) : MODEL pointe sur gpt-oss-120b,
# servi via OpenRouter (meme identifiant de modele que l'ancien hebergement direct Groq --
# OpenRouter route vers un hebergeur compatible du meme modele).
MODEL = "openai/gpt-oss-120b"
# Traduction finale : AfriNLLB (AfriNLP, arXiv:2602.09373, AfricaNLP 2026),
# remplace NLLB-200 (Meta) -- modele de traduction DEDIE (encoder-decoder),
# pas un LLM generaliste instructable -- remplace l'ancien MODEL_TRADUCTION
# via Groq, qui produisait des reponses vides sur le wolof (langue a tres
# faibles ressources, mal couverte par un LLM generaliste). Voir section 13
# ter (chargement + mapping langue -> code FLORES-200).
#
# AfriNLLB = NLLB-200-distilled-600M fine-tune (variante "12enc-12dec-
# full-ft-kd" : fine-tuning complet SANS pruning, avec distillation de
# connaissances depuis NLLB-200-3.3B) sur des corpus curates pour les
# langues africaines -- gains mesures sur FLORES (BLEU/chrF++/COMET
# superieurs au NLLB-200 de base) pour le wolof, le hausa et le yoruba (cf.
# carte du modele HuggingFace AfriNLP/AfriNLLB-12enc-12dec-full-ft-kd).
# NB : le fine-tuning d'AfriNLLB cible explicitement le wolof, le hausa et
# le yoruba. Les autres langues du corpus (igbo, twi/akan, swahili, amharic,
# oromo, shona, zulu) restent produites via le vocabulaire NLLB-200 d'origine
# (200 langues, meme tokenizer), mais leur qualite n'est garantie par aucun
# benchmark publie d'AfriNLLB. A surveiller langue par langue sur le jeu
# d'evaluation (section 17) : c'est precisement pour ca que l'evaluation
# boucle sur LANGUES_CORPUS detecte dans les CSV plutot que sur une liste
# figee.
MODELE_NLLB = "AfriNLP/AfriNLLB-12enc-12dec-full-ft-kd"  # variante full-ft-kd = meilleure qualite, non prunee
# passer a une variante prunee (12enc-8dec / 8enc-8dec, voir la collection
# HuggingFace AfriNLP/afrinllb) si GPU absent et latence trop elevee.

# Mapping langue du corpus -> code FLORES-200 (langue de sortie forcee dans
# AfriNLLB/NLLB-200 via forced_bos_token_id). Couvre TOUTES les langues
# presentes dans les CSV du corpus AfriFact-Health, pas seulement le
# sous-ensemble ouest-africain : le perimetre des langues est desormais
# determine par les donnees (voir detecter_langues_corpus plus bas), pas
# fixe en dur ici.
# NB : ce dictionnaire peut contenir PLUS de langues que le corpus -- seules
# celles reellement presentes dans les CSV entrent dans LANGUES_CORPUS.
LANGUE_VERS_FLORES = {
    # Afrique de l'Ouest
    "english": "eng_Latn",   # langue pivot
    "wolof": "wol_Latn",
    "hausa": "hau_Latn",
    "yoruba": "yor_Latn",
    "igbo": "ibo_Latn",
    "twi": "aka_Latn",       # FLORES-200 modelise la macrolangue akan, pas le twi isole
    # Afrique de l'Est / australe
    "swahili": "swh_Latn",   # swahili cotier (variante standard de FLORES-200)
    "amharic": "amh_Ethi",   # seule langue du corpus en ecriture non latine (ethiopique)
    "oromo": "gaz_Latn",     # FLORES-200 modelise l'oromo occidental central (gaz)
    "shona": "sna_Latn",
    "zulu": "zul_Latn",
}

MODELE_EMBEDDINGS = "BAAI/bge-m3"          # bon rappel multilingue (hausa/yoruba/igbo/...)
MODELE_RERANKER = "BAAI/bge-reranker-v2-m3"

# dataset_test_final_20.csv est reserve a l'EVALUATION : jamais indexe dans la KB (fuite de
# labels sinon). Deux fichiers seulement (train/test), produits par la section 1 bis de CE
# notebook (split 80/20 disjoint par document) -- plus aucune dependance a un chemin Kaggle
# input fige pour le split (reverification anti-fuite independante en section 2 bis).
FICHIERS_KB = [
    os.path.join(base_output, "dataset_train_80.csv"),
]
FICHIER_EVALUATION = os.path.join(base_output, "dataset_test_final_20.csv")

# Colonnes optionnelles supplementaires si un futur CSV en fournit (source/url/...).
COLONNES_METADATA_OPTIONNELLES = ["source", "url", "organisation", "date"]

# --- Perimetre linguistique : detecte dans les CSV, plus jamais fixe en dur ---
#
# Auparavant, LANGUES_CORPUS etait une liste ecrite a la main, restreinte a
# l'Afrique de l'Ouest. Toute langue presente dans les CSV mais absente de
# cette liste etait donc ignoree silencieusement PARTOUT : pas d'index FAISS
# construit (section 9), pas de ligne dans l'evaluation (section 17), pas de
# colonne dans les graphiques du corpus -- sans le moindre avertissement.
# On inverse la logique : les donnees decident du perimetre, et le code
# signale explicitement ce qu'il ne sait pas traiter.
#
# Regle de detection : une langue est retenue si le CSV contient A LA FOIS
# `{langue}_claim` ET `{langue}_evidence` (les deux colonnes indispensables a
# la construction de la KB, section 9). Les colonnes `{langue}_document`
# (facultative, utilisee seulement pour le sujet du document) ne suffisent
# pas.

def detecter_langues_corpus(chemins_csv, langue_pivot="english", min_lignes_non_nulles=1):
    """Retourne la liste des langues effectivement exploitables dans les CSV.

    Une langue est retenue seulement si, dans CHACUN des fichiers
    passes, la colonne `{langue}_claim` ET la colonne `{langue}_evidence`
    existent ET comptent au moins `min_lignes_non_nulles` valeurs non
    nulles. Necessite de lire les CSV en entier (pas seulement l'en-tete) --
    cout accepte, ces fichiers sont deja relus integralement ailleurs dans
    le notebook (section 3, section 9).

    La langue pivot est placee en tete (le reste par ordre alphabetique) :
    plusieurs etapes (repli cross-lingue section 11, traduction section 13
    ter) la traitent comme reference.
    """
    dataframes = {chemin: pd.read_csv(chemin) for chemin in chemins_csv}

    colonnes_communes = None
    for df in dataframes.values():
        colonnes = set(df.columns)
        colonnes_communes = colonnes if colonnes_communes is None else (colonnes_communes & colonnes)

    candidats = {
        colonne[: -len("_claim")]
        for colonne in colonnes_communes
        if colonne.endswith("_claim") and colonne[: -len("_claim")] + "_evidence" in colonnes_communes
    }

    langues = []
    langues_ecartees = {}
    for langue in candidats:
        col_claim, col_evidence = f"{langue}_claim", f"{langue}_evidence"
        comptes = {
            chemin: min(df[col_claim].notna().sum(), df[col_evidence].notna().sum())
            for chemin, df in dataframes.items()
        }
        if min(comptes.values()) >= min_lignes_non_nulles:
            langues.append(langue)
        else:
            langues_ecartees[langue] = comptes

    if langues_ecartees:
        print("[detecter_langues_corpus] langues ecartees -- colonnes presentes mais "
              f"donnees insuffisantes (< {min_lignes_non_nulles} ligne(s) non nulle(s)) :")
        for langue, comptes in langues_ecartees.items():
            detail = ", ".join(f"{os.path.basename(str(c))}={n}" for c, n in comptes.items())
            print(f"  {langue}: {detail}")

    if langue_pivot not in langues:
        raise ValueError(
            f"La langue pivot '{langue_pivot}' est absente ou vide dans les CSV "
            f"(colonnes {langue_pivot}_claim / {langue_pivot}_evidence manquantes ou "
            f"vides). Le pipeline en depend (traduction, repli cross-lingue)."
        )
    return [langue_pivot] + sorted(set(langues) - {langue_pivot})


LANGUE_PIVOT = "english"
LANGUES_CORPUS = detecter_langues_corpus(FICHIERS_KB + [FICHIER_EVALUATION], LANGUE_PIVOT)

# --- PÉRIMÈTRE : TOUTES les langues présentes dans AfrIFact -----------------------
# LANGUES_CORPUS vient de la détection dans les CSV (colonnes {langue}_claim ET {langue}_evidence
# non vides dans chacun des fichiers). Aucune langue n'est écartée en silence.
# Pour restreindre volontairement (ex. économie de quota), renseigner LANGUES_PERIMETRE
# avec une liste ; None = toutes les langues détectées (défaut, choix retenu pour la V2).
LANGUES_PERIMETRE = None
LANGUES_HORS_PERIMETRE = []
if LANGUES_PERIMETRE is not None:
    LANGUES_HORS_PERIMETRE = [lg for lg in LANGUES_CORPUS if lg not in LANGUES_PERIMETRE]
    LANGUES_CORPUS = [lg for lg in LANGUES_CORPUS if lg in LANGUES_PERIMETRE]
assert LANGUE_PIVOT in LANGUES_CORPUS, "langue pivot absente du périmètre"
print(f"Périmètre retenu ({len(LANGUES_CORPUS)}) : {LANGUES_CORPUS} | hors périmètre : {LANGUES_HORS_PERIMETRE}")

# Une langue presente dans les CSV mais absente de LANGUE_VERS_FLORES reste
# pleinement indexee et evaluee (retrieval + verdict) : seule la traduction
# finale de l'explication la concerne. On l'annonce donc explicitement, au
# lieu de la laisser echouer silencieusement au moment de la demo.
LANGUES_SANS_TRADUCTION = [lg for lg in LANGUES_CORPUS if lg not in LANGUE_VERS_FLORES]
print(f"Langues detectees dans les CSV ({len(LANGUES_CORPUS)}) : {LANGUES_CORPUS}")
if LANGUES_SANS_TRADUCTION:
    print(
        f"ATTENTION -- absentes de LANGUE_VERS_FLORES : {LANGUES_SANS_TRADUCTION}. "
        "Elles sont indexees et evaluees normalement, mais l'explication finale "
        "leur sera rendue en anglais (voir _traduire_nllb, section 13 ter). "
        "Ajoute le code FLORES-200 correspondant ci-dessus pour les couvrir."
    )

MAX_APPELS_OUTIL = 2
DOSSIER_INDEX = "faiss_index_chunks"

TAILLE_CHUNK_TOKENS = 120
CHEVAUCHEMENT_CHUNK_TOKENS = 20

NB_CANDIDATS_INITIAUX = 15
NB_DOCS_FINAUX = 3

SEUIL_CONFIANCE_RERANK = 0.15
BUDGET_TOKENS_CONTEXTE = 2500

# Mapping code ISO 639-1 -> langue du corpus. Sert a la comparaison de
# detecteurs (section 13 bis, langid) : etendu a toutes les langues du
# corpus, y compris celles d'Afrique de l'Est/australe. Restreint ensuite
# automatiquement aux seules langues reellement detectees dans les CSV, pour
# que la detection ne puisse jamais renvoyer une langue absente de la KB.
_ISO_VERS_LANGUE_CONNU = {
    "en": "english", "wo": "wolof", "ha": "hausa", "yo": "yoruba",
    "ig": "igbo", "tw": "twi", "sw": "swahili", "am": "amharic",
    "om": "oromo", "sn": "shona", "zu": "zulu",
}
ISO_VERS_LANGUE = {
    iso: langue for iso, langue in _ISO_VERS_LANGUE_CONNU.items() if langue in LANGUES_CORPUS
}

SEUIL_CONFIANCE_HEURISTIQUE = 0.65
SEUIL_ECART_AMBIGU = 0.20

# ABLATION (point critique #5 de la revue) : le reranker compare par defaut
# la requete a l'EVIDENCE seule (voir reranker_documents, section 10), alors
# que le premier etage FAISS indexe claim+evidence. Ce flag permet de tester
# l'alternative (reranking sur claim+evidence) et de mesurer l'ecart sur
# health_test.csv (section 17) plutot que de laisser le choix non valide.
RERANK_SUR_EVIDENCE_SEULE = True

# --- Protocole préenregistré (à ne PAS modifier après avoir vu un résultat de test) ---
SEED_GLOBAL = 42
# Le LLM voit-il le label (SUPPORTS/REFUTES/NEI) des claims proches retrouves dans la KB ?
# False (systeme principal) : le LLM ne voit que claim proche + EVIDENCE -> verification a partir de la preuve.
# True : variante "claim matching" (kNN sur des verdicts connus) -> a rapporter comme ABLATION, jamais en silence.
AFFICHER_LABEL_KB = False
# --- Nature de la base de recherche (DECISION DE CONCEPTION, à fixer AVANT toute exécution) ---
# "corpus_ouvert"  : corpus de PASSAGES des documents sources (OMS), de TOUS les splits, SANS claims ni labels.
#                    Le système doit retrouver le bon passage puis vérifier. Les labels du test restent cachés.
#                    C'est le cadre "retrieval + vérification" d'AfrIFact (à confirmer dans l'article, voir Limites).
# "memoire_fermee" : KB = claims+evidences du TRAIN seul (claim matching). Teste la généralisation à des documents
#                    jamais vus ; un taux élevé de Not_Enough_Information y est attendu.
KB_MODE = "corpus_ouvert"
TAILLE_CHUNK_CORPUS = 250           # tokens par passage (corpus ouvert) ; à comparer sur la validation via Doc-Hit/MRR
CHEVAUCHEMENT_CHUNK_CORPUS = 50
# FRACTION_VALIDATION et FRACTION_TEST supprimees (2026-10-28) : le split train/test est
# desormais fourni en entree (deux fichiers), ce notebook ne calcule plus aucune proportion.
SEUIL_ECHEC_TECHNIQUE_MAX = 0.02    # au-delà : métriques non déclarées
N_BOOTSTRAP = 2000
TEST_LOCK_FILE = "/kaggle/working/TEST_DEJA_EXECUTE.lock"   # empêche un 2e run du test
import random
random.seed(SEED_GLOBAL); np.random.seed(SEED_GLOBAL)
print("Config OK")


# ### 2 bis. Loading the provided split (train/test, 2 files) + anti-leakage check

# In[27]:


# ============================================================================
# SPLIT V3 (2026-10-28, demande explicite de l'auteur ; MIS A JOUR 2026-11-02 : 80/20 au lieu
# de 90/10, les deux fichiers etant desormais produits par la section 1 bis de CE MEME
# notebook plutot que par un chemin Kaggle input fige) : le split train/test est un FAIT
# EXTERNE -- deux fichiers DEJA separes par document sont fournis en entree
# (dataset_train_80.csv ~80% des documents, dataset_test_final_20.csv ~20%), remplacant a la
# fois (a) les trois fichiers bruts (train/validation/test) precedents et (b) le repooling +
# resplit fait par ce notebook jusqu'ici (version du 2026-10-20). IL N'Y A PLUS AUCUN
# JEU DE VALIDATION, NI MEME DE VARIABLE OU DE FICHIER "VALIDATION" nulle part dans ce notebook
# desormais (l'alias _df_val_v2 introduit le 2026-10-20 est entierement retire, de meme que les
# Annexes C et D qui en dependaient -- voir Annexe A, entree 15). Ce notebook se contente de
# CHARGER les deux fichiers et de REVERIFIER l'absence de fuite (document ET evidence
# identique) entre eux -- le split lui-meme, et son propre controle anti-fuite independant,
# sont faits une fois en section 1 bis ; cette cellule ne fait QUE reverifier.
# ============================================================================
import hashlib

_df_train_v2 = pd.read_csv(FICHIERS_KB[0])
_df_test_v2 = pd.read_csv(FICHIER_EVALUATION)
print(f"train : {len(_df_train_v2)} claims, {_df_train_v2['instance_id'].nunique()} documents.")
print(f"test  : {len(_df_test_v2)} claims, {_df_test_v2['instance_id'].nunique()} documents.")

# --- Assertions anti-fuite (bloquantes) : train vs test, documents ET evidence identique.
# Demande explicite de l'auteur ("pas de fuite de donner aussi") : meme si le split est fourni
# en entree (donc deja cense etre propre), on le REVERIFIE ici au lieu de lui faire confiance
# aveuglement -- un fichier mal exporte doit faire planter cette cellule, pas passer en silence. ---
_ids_train, _ids_test = set(_df_train_v2["instance_id"]), set(_df_test_v2["instance_id"])
assert not (_ids_train & _ids_test), f"FUITE documents train/test : {_ids_train & _ids_test}"
assert not (set(_df_train_v2["english_evidence"]) & set(_df_test_v2["english_evidence"])), \
    "FUITE evidence (anglais) train/test"
_cols_ev = [f"{lg}_evidence" for lg in LANGUES_CORPUS
            if f"{lg}_evidence" in _df_train_v2.columns and f"{lg}_evidence" in _df_test_v2.columns]
for _col in _cols_ev:
    _partage = set(_df_train_v2[_col].dropna()) & set(_df_test_v2[_col].dropna())
    assert not _partage, f"FUITE evidences train/test ({_col}) : {_partage}"
print(f"Contrôle d'evidences identiques sur {len(_cols_ev)} langues : OK")
print("Vérification anti-fuite : OK (0 document / 0 evidence partagés entre train et test).")

_n_docs_total = _df_train_v2["instance_id"].nunique() + _df_test_v2["instance_id"].nunique()
print(f"\n[AVERTISSEMENT TAILLE DU TEST] {_df_test_v2['instance_id'].nunique()} documents en test sur "
      f"{_n_docs_total} au total ({100 * _df_test_v2['instance_id'].nunique() / _n_docs_total:.0f}%), "
      f"répartis sur {len(LANGUES_CORPUS)} langues : les intervalles de confiance par langue (bootstrap, "
      "section 8 bis) seront nécessairement très larges avec un effectif aussi réduit. À présenter "
      "explicitement comme limite dans le mémoire.")

# --- Sauvegarde locale (reproductibilité / cache des index FAISS, PAS un resplit) ---
_DOSSIER_V2 = os.path.abspath("/kaggle/working/dataset_heath_v2" if os.path.isdir("/kaggle/working") else "./dataset_heath_v2")
os.makedirs(_DOSSIER_V2, exist_ok=True)
_chemin_train_v2 = os.path.join(_DOSSIER_V2, "health_train_v2.csv")
_chemin_test_v2 = os.path.join(_DOSSIER_V2, "health_test_v2.csv")
_df_train_v2.to_csv(_chemin_train_v2, index=False)
_df_test_v2.to_csv(_chemin_test_v2, index=False)

FICHIERS_KB = [_chemin_train_v2]            # <-- KB (mode memoire_fermee) = train UNIQUEMENT
FICHIER_EVALUATION = _chemin_test_v2        # test final, une seule exécution

_manifeste = {"methode": "deux fichiers pre-separes par document, produits par la section 1 "
                         "bis de ce meme notebook (dataset_train_80.csv / "
                         "dataset_test_final_20.csv, split 80/20 stratifie et disjoint par "
                         "document) ; aucun resplit refait ici ; aucun jeu de validation "
                         "(2026-10-28, mis a jour 80/20 le 2026-11-02).",
              "splits": {}}
for _nom, _d, _p in [("train", _df_train_v2, _chemin_train_v2), ("test", _df_test_v2, _chemin_test_v2)]:
    _manifeste["splits"][_nom] = {"claims": len(_d), "documents": int(_d["instance_id"].nunique()),
        "classes": _d["class"].value_counts().to_dict(), "sha256": hashlib.sha256(open(_p, "rb").read()).hexdigest()}
    print(f"  {_nom}: {len(_d)} claims, {_d['instance_id'].nunique()} documents, classes={_d['class'].value_counts().to_dict()}")
json.dump(_manifeste, open(os.path.join(_DOSSIER_V2, "split_manifest.json"), "w"), indent=2)

# Le split fourni ne doit pas faire perdre de langue exploitable
_MIN_LIGNES_UTILES = 10
_effectifs = pd.DataFrame({
    _nom: {lg: int(min(_d[f"{lg}_claim"].notna().sum(), _d[f"{lg}_evidence"].notna().sum())) for lg in LANGUES_CORPUS}
    for _nom, _d in [("train", _df_train_v2), ("test", _df_test_v2)]})
print("\nLignes exploitables par langue et par jeu :"); print(_effectifs.to_string())
assert (_effectifs > 0).all().all(), "Une langue est vide dans train ou test : évaluation impossible pour elle."
_langues_faibles = _effectifs[(_effectifs < _MIN_LIGNES_UTILES).any(axis=1)].index.tolist()
if _langues_faibles:
    print(f"\n[AVERTISSEMENT] effectif < {_MIN_LIGNES_UTILES} dans au moins un jeu pour : {_langues_faibles}. "
          "Ces langues restent évaluées, mais leurs résultats seront à présenter comme indicatifs (IC très larges).")
_manifeste["effectifs_par_langue"] = _effectifs.to_dict()
json.dump(_manifeste, open(os.path.join(_DOSSIER_V2, "split_manifest.json"), "w"), indent=2)
print(f"\nLangues du périmètre ({len(LANGUES_CORPUS)}) : {LANGUES_CORPUS}")

# Ajout (2026-10-29, demande explicite) : le tableau d'effectifs ci-dessus en graphique --
# plus parlant que les chiffres seuls.
import matplotlib.pyplot as plt
_x_eff = np.arange(len(LANGUES_CORPUS)); _w_eff = 0.35
fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(LANGUES_CORPUS)), 4.3))
ax.bar(_x_eff - _w_eff / 2, _effectifs["train"].reindex(LANGUES_CORPUS), width=_w_eff, label="train", color="#0072B2")
ax.bar(_x_eff + _w_eff / 2, _effectifs["test"].reindex(LANGUES_CORPUS), width=_w_eff, label="test", color="#E69F00")
ax.axhline(_MIN_LIGNES_UTILES, color="#767676", linestyle="--", linewidth=1, label=f"seuil minimal ({_MIN_LIGNES_UTILES})")
ax.set_xticks(_x_eff); ax.set_xticklabels(LANGUES_CORPUS, rotation=30, ha="right")
ax.set_ylabel("Lignes exploitables"); ax.legend(frameon=False)
ax.set_title("Effectifs exploitables par langue (train / test)", loc="left", fontsize=10)
plt.tight_layout(); plt.show()


# In[28]:


# --- Graphiques exploratoires du corpus (calculables sans modele -- retrieval/LLM non requis) ---
import matplotlib.pyplot as plt

# Palette Okabe-Ito (lisible en daltonisme), repetee autant de fois que
# necessaire : le corpus peut contenir plus de langues que de couleurs de
# base depuis que LANGUES_CORPUS est detecte dans les CSV (section 2).
_PALETTE_BASE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
_PALETTE = [_PALETTE_BASE[i % len(_PALETTE_BASE)] for i in range(max(len(LANGUES_CORPUS), 6))]
_INK, _MUTED, _GOOD, _CRITICAL = "#333333", "#767676", "#009E73", "#D55E00"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#B5B5B5", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5",
})

# _df_tout (train+test) pour les graphiques B/C ci-dessous.
_df_tout = pd.concat([_df_train_v2, _df_test_v2], ignore_index=True)

# B. Heterogeneite du nombre de claims par document
fig, ax = plt.subplots(figsize=(5.5, 4))
_counts = _df_tout.groupby("instance_id").size()
ax.hist(_counts, bins=range(_counts.min(), _counts.max() + 2), color=_PALETTE[0],
        edgecolor="white", align="left")
ax.set_xlabel("Nombre de claims pour un meme document"); ax.set_ylabel("Nombre de documents")
ax.set_title(f"Heterogeneite des documents ({_counts.min()}-{_counts.max()} claims/doc, "
             f"mediane={int(_counts.median())})", loc="left")
plt.tight_layout(); plt.show()

# C. Longueur de l'evidence par langue (asymetrie anglais vs langues africaines)
fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(LANGUES_CORPUS)), 4.3))
_moyennes, _ecarts = [], []
for _lg in LANGUES_CORPUS:
    _w = _df_tout[f"{_lg}_evidence"].dropna().apply(lambda t: len(str(t).split()))
    _moyennes.append(_w.mean()); _ecarts.append(_w.std())
_bars = ax.bar(LANGUES_CORPUS, _moyennes, yerr=_ecarts, capsize=4,
               color=_PALETTE[: len(LANGUES_CORPUS)], error_kw={"ecolor": _MUTED})
ax.tick_params(axis="x", rotation=45)
for _etiquette in ax.get_xticklabels():
    _etiquette.set_ha("right")
for b, m in zip(_bars, _moyennes):
    ax.text(b.get_x() + b.get_width() / 2, m + 3, f"{m:.0f}", ha="center")
ax.set_ylabel("Longueur moyenne de l'evidence (mots)")
ax.set_title("Longueur de l'evidence par langue -- la troncature evidence[:500 caracteres] "
              "(section 9) penalise plus les langues africaines, plus verbeuses", loc="left", fontsize=10)
plt.tight_layout(); plt.show()

print("2 graphiques generes (claims/document, longueur evidence par langue).")


# ## 3. Pipeline components (unchanged from V1)

# ## 3. Token counting (tiktoken) + text splitter

# In[29]:


_encodeur_tokens = tiktoken.get_encoding("cl100k_base")

def _compter_tokens(texte: str) -> int:
    return len(_encodeur_tokens.encode(texte))

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=TAILLE_CHUNK_TOKENS,
    chunk_overlap=CHEVAUCHEMENT_CHUNK_TOKENS,
    length_function=_compter_tokens,
    separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
)
print("Tokenizer + splitter OK")


# ## 4. State (InputState / WorkingState / OutputState)

# In[30]:


class InputState(TypedDict):
    message: str
    langue_cible: Optional[str]


class OutputState(TypedDict):
    verdict: Optional[str]
    confiance: Optional[float]
    comparaison_claim_evidence: Optional[str]
    preuves_contradictoires: Optional[bool]
    documents_utilises: Optional[List[str]]
    explication: Optional[str]


class WorkingState(TypedDict):
    langue_source: Optional[str]
    est_multilingue: bool
    langue_recherche: Optional[str]
    claim: Optional[str]
    nb_appels_outil: int
    # Contexte RAG deja consolide/deduplique sur tous les appels a l'outil
    # effectues jusqu'ici (voir noeud_execution_outils). Utilise par le
    # verdict force en fin de boucle -- jamais par relecture de `messages`.
    contexte_rag: Optional[str]
    messages: Annotated[List, add_messages]


class GraphState(InputState, WorkingState, OutputState):
    """State complet, interne au graphe (union des 3 vues ci-dessus)."""

print("States OK")


# ## 5. Embedding model
# 
# This cell downloads/loads the embedding model configured in `MODELE_EMBEDDINGS` (`BAAI/bge-m3`) via SentenceTransformer.
# If this hangs or crashes, the problem is here (network, memory, library version).

# In[31]:


import torch
# Detection automatique du device : GPU si disponible, sinon CPU.
# bge-m3 (~560M parametres) est lourd sur CPU -- si un GPU est
# disponible (local ou notebook cloud), l'utiliser change radicalement
# le temps d'encodage (indexation initiale ET recherche a chaque appel
# de l'outil rechercher_connaissances).
_device_modeles = "cuda" if torch.cuda.is_available() else "cpu"

_modele_embeddings = SentenceTransformer(MODELE_EMBEDDINGS, device=_device_modeles)
print("Modele d'embeddings charge :", MODELE_EMBEDDINGS, "| device:", _device_modeles)


# In[32]:


def _encoder(textes: List[str], est_une_requete: bool) -> np.ndarray:
    # NOTE : bge-m3 n'a pas besoin des prefixes "query: " / "passage: "
    # (c'etait specifique aux modeles e5). On encode le texte brut.
    vecteurs = _modele_embeddings.encode(
        textes,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecteurs, dtype="float32")


_cache_embeddings_requete: Dict[str, np.ndarray] = {}


def _encoder_requete_cache(requete: str) -> np.ndarray:
    if requete not in _cache_embeddings_requete:
        _cache_embeddings_requete[requete] = _encoder([requete], est_une_requete=True)
    return _cache_embeddings_requete[requete]

print("Fonctions d'encodage OK")


# ## 6. Reranking model (CrossEncoder)
# 
# Separate loading of the reranker: if the pipeline crashes only at this step,
# the problem is isolated to the CrossEncoder (weights too heavy, device, etc.).

# In[33]:


_reranker = CrossEncoder(MODELE_RERANKER, device=_device_modeles)
print("Reranker charge :", MODELE_RERANKER, "| device:", _device_modeles)


# ## 7. Document chunking

# In[34]:


def _chunker_documents(documents: List[Tuple[str, dict]]) -> Tuple[List[str], List[dict]]:
    chunks: List[str] = []
    metadonnees: List[dict] = []
    vus = set()
    for texte_document, meta_document in documents:
        for morceau in _splitter.split_text(texte_document):
            if morceau in vus:
                continue
            vus.add(morceau)
            chunks.append(morceau)
            metadonnees.append(meta_document)
    return chunks, metadonnees

print("_chunker_documents OK")


# ## 8. `IndexLangue` class (per-language FAISS index)

# In[35]:


class IndexLangue:
    def __init__(self, langue: str, documents: List[Tuple[str, dict]], chunker: bool = True):
        """chunker=True (defaut) : decoupe chaque document via _chunker_documents
        (comportement historique, adapte a de longs documents source).
        chunker=False : indexe chaque (texte, meta) TEL QUEL, sans le redecouper --
        a utiliser quand le texte est deja une unite courte et coherente (ex: un
        claim + un debut d'evidence dans BaseConnaissancesMultilingue, section 9),
        pour eviter qu'un texte de ~120-150 tokens soit scinde en 2 chunks dont un
        seul serait retrouve par la recherche vectorielle (voir revue de code)."""
        self.langue = langue
        os.makedirs(DOSSIER_INDEX, exist_ok=True)

        # Le nom du modele est inclus dans le nom de fichier : evite de recharger
        # un cache construit avec un embedding de dimension differente.
        slug_modele = MODELE_EMBEDDINGS.replace("/", "__")
        chemin_index = os.path.join(DOSSIER_INDEX, f"{langue}__{slug_modele}.faiss")
        chemin_textes = os.path.join(DOSSIER_INDEX, f"{langue}__{slug_modele}_textes.pkl")
        chemin_meta = os.path.join(DOSSIER_INDEX, f"{langue}__{slug_modele}_meta.pkl")
        chemin_hash = os.path.join(DOSSIER_INDEX, f"{langue}__{slug_modele}_hash.txt")

        if chunker:
            chunks, metadonnees = _chunker_documents(documents)
        else:
            # Pas de redecoupage : dedup exacte sur le texte, comme le fait
            # _chunker_documents, mais sans passer par le splitter.
            chunks, metadonnees = [], []
            vus_sans_chunk = set()
            for texte_document, meta_document in documents:
                if texte_document in vus_sans_chunk:
                    continue
                vus_sans_chunk.add(texte_document)
                chunks.append(texte_document)
                metadonnees.append(meta_document)

        # Hash du contenu (pas juste le nombre de chunks) : un CSV modifie sans
        # changer le nombre de chunks ne doit pas reutiliser silencieusement un
        # index perime.
        hash_contenu = hashlib.sha256((str(chunker) + "|" + "\n".join(chunks)).encode("utf-8")).hexdigest()

        cache_present = (
            os.path.exists(chemin_index)
            and os.path.exists(chemin_textes)
            and os.path.exists(chemin_meta)
            and os.path.exists(chemin_hash)
        )
        cache_valide = False
        if cache_present:
            with open(chemin_hash, "r") as f:
                hash_sauvegarde = f.read().strip()
            cache_valide = (hash_sauvegarde == hash_contenu)

        if cache_valide:
            self.index = faiss.read_index(chemin_index)
            with open(chemin_textes, "rb") as f:
                self.textes = pickle.load(f)
            with open(chemin_meta, "rb") as f:
                self.metadonnees = pickle.load(f)
            return

        self.textes = chunks
        self.metadonnees = metadonnees
        vecteurs = _encoder(chunks, est_une_requete=False)
        dimension = vecteurs.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vecteurs)

        faiss.write_index(self.index, chemin_index)
        with open(chemin_textes, "wb") as f:
            pickle.dump(self.textes, f)
        with open(chemin_meta, "wb") as f:
            pickle.dump(self.metadonnees, f)
        with open(chemin_hash, "w") as f:
            f.write(hash_contenu)

    def rechercher(self, requete: str, k: int = NB_CANDIDATS_INITIAUX) -> List[dict]:
        vec_requete = _encoder_requete_cache(requete)
        k_effectif = min(k, len(self.textes))
        scores, indices = self.index.search(vec_requete, k_effectif)
        resultats = []
        for score, i in zip(scores[0], indices[0]):
            if i == -1:
                continue
            resultats.append({
                "texte": self.textes[i],
                "score_faiss": float(score),
                "metadata": {**self.metadonnees[i], "langue": self.langue},
            })
        return resultats

print("Classe IndexLangue OK")


# ### 8 bis. Truncation budget (computed on TRAIN only)

# In[36]:


# CORRECTIF (2026-10-29, point 4 de l'audit externe, confirme empiriquement : 68% des
# evidences amhariques depassaient un budget UNIQUE pool sur toutes les langues, contre 0%
# pour l'anglais -- tiktoken/cl100k_base, entraine sur de l'anglais, sur-decoupe en
# sous-tokens les ecritures non latines comme le guèze (amharique), donc "le meme nombre de
# tokens tiktoken" ne represente PAS le meme volume d'information selon la langue). Le budget
# est desormais calcule SEPAREMENT PAR LANGUE (90e percentile propre a chacune) -- par
# construction, ~90% des evidences de CHAQUE langue passeront sous SON PROPRE budget, la
# meme garantie qu'avant pour l'anglais seul, etendue equitablement a toutes les langues.
# Ne corrige pas le choix de tiktoken comme proxy (toujours pas le tokenizer des modeles
# reellement utilises -- bge-m3/reranker/gpt-oss-120b -- limite documentee en section 11), mais
# elimine la consequence directe mesuree : une langue qui perd systematiquement beaucoup
# plus d'evidence que les autres avant la recherche/verification.
_longueurs_evidence_tokens_par_langue = {
    _lg: _df_train_v2[f"{_lg}_evidence"].dropna().apply(lambda t: _compter_tokens(str(t)))
    for _lg in LANGUES_CORPUS
}

MAX_TOKENS_EVIDENCE_ENRICHIE = {
    _lg: int(_longueurs.quantile(0.90)) for _lg, _longueurs in _longueurs_evidence_tokens_par_langue.items()
}
# Repli (langue absente du dict, ne devrait pas arriver pour une langue de LANGUES_CORPUS) :
# le budget le plus restrictif, par precaution plutot que par optimisme.
_BUDGET_EVIDENCE_REPLI = min(MAX_TOKENS_EVIDENCE_ENRICHIE.values())

_longueurs_evidence_tokens = pd.concat(_longueurs_evidence_tokens_par_langue.values(), ignore_index=True)
print(f"MAX_TOKENS_EVIDENCE_ENRICHIE (par langue, 90e percentile propre a chacune) : "
      f"{MAX_TOKENS_EVIDENCE_ENRICHIE}")
print(f"[ancien budget commun, pour comparaison uniquement] : {int(_longueurs_evidence_tokens.quantile(0.90))} "
      f"tokens ({len(_longueurs_evidence_tokens)} evidences, toutes langues confondues)")
print(_longueurs_evidence_tokens.describe().round(1))
print("\nTaux de troncature AVANT ce correctif (budget commun) vs APRES (budget par langue) :")
_budget_commun_ancien = int(_longueurs_evidence_tokens.quantile(0.90))
_troncature_avant, _troncature_apres = [], []
for _lg in LANGUES_CORPUS:
    _l = _longueurs_evidence_tokens_par_langue[_lg]
    _part_tronquee_avant = (_l > _budget_commun_ancien).mean()
    _part_tronquee_apres = (_l > MAX_TOKENS_EVIDENCE_ENRICHIE[_lg]).mean()
    _troncature_avant.append(_part_tronquee_avant); _troncature_apres.append(_part_tronquee_apres)
    print(f"  {_lg}: {_part_tronquee_avant:.0%} tronquees avant (budget commun {_budget_commun_ancien}) "
          f"-> {_part_tronquee_apres:.0%} apres (budget propre {MAX_TOKENS_EVIDENCE_ENRICHIE[_lg]})")

# Ajout (2026-10-29, demande explicite) : le tableau avant/apres ci-dessus en graphique.
import matplotlib.pyplot as plt
_x_tr = np.arange(len(LANGUES_CORPUS)); _w_tr = 0.35
fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(LANGUES_CORPUS)), 4.3))
ax.bar(_x_tr - _w_tr / 2, [v * 100 for v in _troncature_avant], width=_w_tr, label="avant (budget commun)", color="#D55E00")
ax.bar(_x_tr + _w_tr / 2, [v * 100 for v in _troncature_apres], width=_w_tr, label="apres (budget par langue)", color="#009E73")
ax.axhline(10, color="#767676", linestyle="--", linewidth=1, label="cible ~10%")
ax.set_xticks(_x_tr); ax.set_xticklabels(LANGUES_CORPUS, rotation=30, ha="right")
ax.set_ylabel("Evidences tronquees (%)"); ax.legend(frameon=False)
ax.set_title("Biais tiktoken par langue : taux de troncature avant / apres correctif", loc="left", fontsize=10)
plt.tight_layout(); plt.show()


# ## 9. `BaseConnaissancesMultilingue` class (CSV loading + per-language index)

# In[37]:


def _extraire_sujet_document(texte_document) -> str:
    """Extrait le titre/sujet d'un document source (ex: "Tetanus", "Ebola
    virus disease", "Infant nutrition") a partir de son texte brut.

    Ce corpus ne fournit aucune colonne source/url/organisation/date (voir
    COLONNES_METADATA_OPTIONNELLES, qui reste donc vide en pratique) -- le
    seul element de tracabilite reellement disponible est le document WHO
    d'origine (colonne `{langue}_document`), dont le texte commence
    systematiquement par un titre suivi de 2+ espaces puis d'un label de
    section (ex: "Overview:", "Gamsashshen bayani:", "Gis-gis:"...). On isole
    donc le premier segment separe par 2+ espaces consecutifs, commun a
    toutes les langues du corpus malgre la variation du label de section.
    """
    if not isinstance(texte_document, str) or not texte_document.strip():
        return ""
    segments = re.split(r"\s{2,}", texte_document.strip())
    return segments[0].strip() if segments else ""


class BaseConnaissancesMultilingue:
    """Charge les CSV et construit un index FAISS par langue sur le claim
    enrichi (claim + debut de l'evidence).

    Cette classe ne fait QUE la recherche vectorielle initiale (rapide,
    approximative). Le reranking (etape couteuse, un seul CrossEncoder) est
    fait une seule fois, en aval, dans reranker_documents (section 10) --
    voir le changelog en tete de notebook : avant, le reranking tournait ici
    ET dans reranker_documents, sur deux signaux differents.
    """

    def __init__(self, chemins_csv: List[str], langues: List[str] = LANGUES_CORPUS):
        frames = [pd.read_csv(chemin) for chemin in chemins_csv]
        df = pd.concat(frames, ignore_index=True)

        self.index_par_langue = {}

        for langue in langues:
            colonne_claim = f"{langue}_claim"
            colonne_evidence = f"{langue}_evidence"
            colonne_document = f"{langue}_document"
            if colonne_claim not in df.columns or colonne_evidence not in df.columns:
                continue
            document_disponible = colonne_document in df.columns

            documents_enrichis = []
            for _, ligne in df.iterrows():
                claim = ligne[colonne_claim]
                evidence = ligne[colonne_evidence]
                label = ligne.get("class", "unknown")
                id_doc = ligne.get("id", f"doc_{_}")
                instance_id = ligne.get("instance_id")

                # Texte enrichi pour l'index principal (embedding uniquement).
                # Troncature en TOKENS (MAX_TOKENS_EVIDENCE_ENRICHIE, calibree sur le
                # corpus multilingue complet -- section 8 bis), PAS en caracteres : une
                # troncature en caracteres coupe plus tot, en proportion du contenu, les
                # langues africaines (plus verbeuses que l'anglais pour la meme idee).
                _ids_evidence = _encodeur_tokens.encode(str(evidence))
                # Budget propre a `langue` (voir section 8 bis).
                _budget_langue = MAX_TOKENS_EVIDENCE_ENRICHIE.get(langue, _BUDGET_EVIDENCE_REPLI)
                evidence_tronquee = _encodeur_tokens.decode(_ids_evidence[:_budget_langue])
                texte_enrichi = f"{claim}. {evidence_tronquee}"

                meta = {
                    "claim": claim,
                    "evidence": evidence,
                    "label": label,
                    "id": id_doc,
                    "langue": langue,
                }
                if instance_id is not None and pd.notna(instance_id):
                    meta["instance_id"] = instance_id

                # Sujet du document source : seule vraie tracabilite
                # disponible dans ce corpus (voir _extraire_sujet_document
                # ci-dessus) -- affiche au LLM via construire_contexte, et
                # cite comme "source" par _rediger_analyse (section 14).
                if document_disponible:
                    sujet = _extraire_sujet_document(ligne.get(colonne_document))
                    if sujet:
                        meta["sujet_document"] = sujet

                documents_enrichis.append((texte_enrichi, meta))

            # chunker=False (voir IndexLangue, section 8) : ces entrees sont deja
            # une unite courte (claim + debut d'evidence), les re-decouper en
            # chunks de 120 tokens romprait l'unite claim/evidence et ferait
            # porter l'embedding sur un fragment au lieu du texte complet.
            self.index_par_langue[langue] = IndexLangue(
                f"{langue}_enriched", documents_enrichis, chunker=False
            )

    def rechercher(self, langue: str, requete: str, k: int = NB_CANDIDATS_INITIAUX) -> List[dict]:
        """Recherche vectorielle seule (FAISS), sans reranking -- voir
        reranker_documents (section 10) pour l'unique passage de reranking.

        Normalise `langue` (le LLM ne respecte pas toujours exactement la
        casse/format attendu, ex: "English" au lieu de "english" -- observe
        lors de la comparaison de modeles, section 18 bis) -- fallback sur
        LANGUE_PIVOT si la langue normalisee reste absente de l'index,
        plutot que de crasher avec un KeyError.
        """
        langue_normalisee = str(langue).strip().lower()
        if langue_normalisee not in self.index_par_langue:
            langue_normalisee = LANGUE_PIVOT
        return self.index_par_langue[langue_normalisee].rechercher(requete, k=k)


# ## 4. Search base (depending on `KB_MODE`)

# In[38]:


# ============================================================================
# Base de recherche : dépend de KB_MODE (voir section 2).
# ============================================================================
assert KB_MODE in ("corpus_ouvert", "memoire_fermee"), "KB_MODE inconnu"

# Robustesse : si le dossier du split ou ses CSV ont disparu (répertoire de travail changé, nettoyage...), on les recrée
# à l'identique depuis les DataFrames en mémoire (écriture déterministe : le contenu et le hash du split ne changent pas).
os.makedirs(_DOSSIER_V2, exist_ok=True)
for _d, _p in [(_df_train_v2, _chemin_train_v2), (_df_test_v2, _chemin_test_v2)]:
    if not os.path.exists(_p):
        _d.to_csv(_p, index=False); print(f"[reconstruit] {_p}")

class CorpusDocumentsOuvert:
    """Corpus de PASSAGES des documents sources, SANS claim, SANS label, SANS evidence annotée.
    Interface identique à BaseConnaissancesMultilingue (rechercher / index_par_langue)."""
    def __init__(self, chemins_csv, langues=LANGUES_CORPUS):
        df = pd.concat([pd.read_csv(c) for c in chemins_csv], ignore_index=True)
        _splitter_corpus = RecursiveCharacterTextSplitter(
            chunk_size=TAILLE_CHUNK_CORPUS, chunk_overlap=CHEVAUCHEMENT_CHUNK_CORPUS, length_function=_compter_tokens,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""])
        self.index_par_langue = {}
        self.sans_document = []
        for langue in langues:
            col_doc, col_ev = f"{langue}_document", f"{langue}_evidence"
            if col_doc in df.columns:
                sous = df.dropna(subset=[col_doc]).drop_duplicates(subset=["instance_id"])
                sources = [(str(l[col_doc]), l["instance_id"], _extraire_sujet_document(l[col_doc])) for _, l in sous.iterrows()]
            elif col_ev in df.columns:      # repli : passages d'evidence dédupliqués (signalé)
                self.sans_document.append(langue)
                sous = df.dropna(subset=[col_ev]).drop_duplicates(subset=[col_ev])
                sources = [(str(l[col_ev]), l["instance_id"], "") for _, l in sous.iterrows()]
            else:
                continue
            passages = []
            for texte, iid, sujet in sources:
                for morceau in _splitter_corpus.split_text(texte):
                    meta = {"instance_id": iid, "id": f"{iid}"}
                    if sujet: meta["sujet_document"] = sujet
                    passages.append((morceau, meta))
            self.index_par_langue[langue] = IndexLangue(f"{langue}_corpus_{TAILLE_CHUNK_CORPUS}", passages, chunker=False)
        if self.sans_document:
            print(f"[avertissement] pas de colonne *_document pour {self.sans_document} : repli sur les passages d'evidence.")

    def rechercher(self, langue: str, requete: str, k: int = NB_CANDIDATS_INITIAUX) -> List[dict]:
        langue_normalisee = str(langue).strip().lower()
        if langue_normalisee not in self.index_par_langue:
            langue_normalisee = LANGUE_PIVOT
        return self.index_par_langue[langue_normalisee].rechercher(requete, k=k)

if KB_MODE == "memoire_fermee":
    # Aucun fichier "validation" nulle part (2026-10-28) : on vérifie seulement que le TEST
    # n'est pas dans la KB.
    assert FICHIER_EVALUATION not in FICHIERS_KB
    _ids_kb = set(pd.concat([pd.read_csv(c) for c in FICHIERS_KB])["instance_id"])
    assert not (_ids_kb & set(pd.read_csv(FICHIER_EVALUATION)["instance_id"])), "test dans la KB"
    print(f"MÉMOIRE FERMÉE : {len(FICHIERS_KB)} fichier(s) train, "
          f"{len(_ids_kb)} documents. Aucune fuite test.\n"
          "[LIMITE] aucune validation distincte pour ce mode : tout seuil de similarité éventuellement "
          "calibré le serait sur les mêmes documents que la KB.")
    kb = BaseConnaissancesMultilingue(FICHIERS_KB)
else:
    # Développement : TRAIN seul joue le rôle de dev (aucun entraînement de poids dans ce système ; plus de
    # fichier "validation" distinct depuis que train+validation ont été fusionnés en un seul train, section 2).
    # Aucun fichier de validation distinct : _df_dev = _df_train_v2.
    _df_dev = _df_train_v2
    assert not (set(_df_dev["instance_id"]) & set(_df_test_v2["instance_id"])), "dev et test partagent des documents"
    print(f"Jeu de développement (= TRAIN, aucun fichier 'validation' distinct) : {len(_df_dev)} claims, "
          f"{_df_dev['instance_id'].nunique()} documents (disjoint du test au niveau document).")
    kb = CorpusDocumentsOuvert([_chemin_train_v2, _chemin_test_v2])
    for _lg, _idx in kb.index_par_langue.items():                    # garde-fou : le corpus ne contient ni claim ni label
        assert all(not ({"claim", "label", "evidence"} & set(m)) for m in _idx.metadonnees[:500]), "metadonnée interdite dans le corpus"
    print("CORPUS OUVERT : passages de documents de train+test ; "
          "AUCUN claim, AUCUN label, AUCUNE evidence annotée indexés.\n"
          "Les labels du test restent cachés ; le test reste disjoint du train au niveau document.")

print("Langues indexées:", list(kb.index_par_langue.keys()))
for lg, idx in kb.index_par_langue.items():
    print(f"  {lg}: {len(idx.textes)} passages")


# ## 10. Reranking + context construction

# In[39]:


def reranker_documents(requete: str, candidats: List[dict], k: int = NB_DOCS_FINAUX) -> List[dict]:
    """Unique passage de reranking (CrossEncoder), applique une seule fois
    par recherche. Compare la requete a l'EVIDENCE (texte de preuve) quand
    elle est disponible en metadata, plutot qu'au chunk indexe -- c'est
    l'evidence, pas le claim enrichi, qui doit determiner la pertinence."""
    if not candidats:
        return []
    # RERANK_SUR_EVIDENCE_SEULE=True (defaut) : comportement historique, compare
    # la requete a l'evidence. RERANK_SUR_EVIDENCE_SEULE=False : compare a
    # claim+evidence (le meme texte que celui indexe par FAISS) -- a activer
    # pour l'ablation demandee en revue de code (mesurer l'ecart sur
    # health_test.csv, section 17, avant de figer un choix definitif).
    def _texte_pour_rerank(c):
        if KB_MODE == "corpus_ouvert":
            # En corpus_ouvert, le passage indexe (c["texte"]) EST la preuve : il n'existe
            # pas de champ "evidence" distinct en metadata. RERANK_SUR_EVIDENCE_SEULE n'a
            # donc AUCUN effet dans ce mode (les deux branches renverraient le meme texte) --
            # on le rend explicite plutot que de laisser l'ablation de la cellule 79
            # silencieusement ne rien mesurer.
            return c["texte"]
        if RERANK_SUR_EVIDENCE_SEULE:
            return c["metadata"].get("evidence") or c["texte"]
        return c["texte"]
    paires = [[requete, _texte_pour_rerank(c)] for c in candidats]
    scores_rerank = _reranker.predict(paires)
    for candidat, score in zip(candidats, scores_rerank):
        candidat["score_rerank"] = float(score)
    classement = sorted(candidats, key=lambda c: c["score_rerank"], reverse=True)
    return classement[:k]


def construire_contexte(documents: List[dict], budget_tokens: int = BUDGET_TOKENS_CONTEXTE) -> str:
    if not documents:
        return "Aucun document trouve."

    vus = set()
    morceaux: List[str] = []
    tokens_utilises = 0

    meilleur_score = max((d.get("score_rerank", 0.0) for d in documents), default=0.0)
    if meilleur_score < SEUIL_CONFIANCE_RERANK:
        entete = (
            "[NOTE CONFIANCE FAIBLE] Les meilleurs passages retrouves ont un "
            "score de pertinence bas -- envisage de reformuler ta requete "
            "(synonymes, formulation plus generale) avant de conclure.\n"
        )
        morceaux.append(entete)
        tokens_utilises += _compter_tokens(entete)

    for document in documents:
        # "texte" est le CLAIM indexe ; l'evidence associee vit dans metadata.
        # On les affiche separement pour que le LLM compare claim vs preuve.
        meta = document.get("metadata", {})
        if KB_MODE == "corpus_ouvert":      # passage de document : pas de claim associé, le passage EST la preuve
            claim_trouve, evidence = "", document["texte"].strip()
        else:
            claim_trouve = (meta.get("claim") or document["texte"]).strip()
            evidence = (meta.get("evidence") or "").strip()
        if not claim_trouve and not evidence:
            continue

        cle_dedup = (claim_trouve, evidence)
        if cle_dedup in vus:
            continue

        meta_annexe = {
            cle: valeur
            for cle, valeur in meta.items()
            if cle not in (("claim", "evidence") + (() if AFFICHER_LABEL_KB else ("label",)))
        }
        meta_lisible = ", ".join(f"{cle}: {valeur}" for cle, valeur in meta_annexe.items())

        entete_doc = (
            f"[score_faiss={document.get('score_faiss', 0.0):.2f} "
            f"score_pertinence={document.get('score_rerank', 0.0):.2f}"
            + (f" | {meta_lisible}" if meta_lisible else "")
            + "]\n"
        )
        bloc = (
            entete_doc
            + (f"CLAIM proche trouvee dans la base : {claim_trouve}\n" if claim_trouve else "")
            + f"EVIDENCE associee : {evidence if evidence else '(aucune)'}"
        )
        if AFFICHER_LABEL_KB and "label" in meta_annexe:
            bloc += (
                f"\nLabel connu pour CE claim proche : {meta_annexe['label']} "
                "(indice, PAS une verite automatique pour l'affirmation "
                "utilisateur -- une simple negation ou nuance peut inverser "
                "le verdict, verifie toujours via l'evidence)"
            )

        nb_tokens_bloc = _compter_tokens(bloc)

        if tokens_utilises + nb_tokens_bloc > budget_tokens:
            tokens_restants = budget_tokens - tokens_utilises
            if tokens_restants > 50:
                ids_tronques = _encodeur_tokens.encode(bloc)[:tokens_restants]
                morceaux.append(_encodeur_tokens.decode(ids_tronques))
            break

        vus.add(cle_dedup)
        morceaux.append(bloc)
        tokens_utilises += nb_tokens_bloc

    return "\n---\n".join(morceaux)

if KB_MODE == "corpus_ouvert" and not RERANK_SUR_EVIDENCE_SEULE:
    print("[ATTENTION] KB_MODE=corpus_ouvert : RERANK_SUR_EVIDENCE_SEULE n'a aucun effet ici "
          "(pas de champ 'evidence' distinct en metadata, cf. _texte_pour_rerank) -- "
          "l'ablation de la cellule 79 ne mesurerait rien dans ce mode.")
print("reranker_documents / construire_contexte OK (un seul passage de reranking)")


# ### 4 bis. Open-corpus retrieval diagnostic (no LLM call, no tokens consumed)
# 
# **Exact** measurement (no judgment embedding, hence no circularity): does the retrieved passage come from the **claim's own document**?
# Doc-Hit@k, MRR, and a "random draw" reference. Functions defined here, applied to the TEST set in section 10
# (no separate development/validation set has existed since 2026-10-28 to run them on beforehand).

# ## Plotting functions for results (added 2026-10-20, explicit request from the author)
# 
# All official numeric results (validation, test, model comparisons, EASE, etc.) are now accompanied by a chart, in addition to -- never instead of -- the text printouts already produced by `rapport_metriques`/`calculer_calibration`/`bootstrap_accuracy_cluster` (section 5bis/17bis): same data, same computation, just a second, graphical display. The three functions below are defined once here and called at each result further down.

# In[40]:


import matplotlib.pyplot as plt
import seaborn as sns

_PALETTE_RESULTATS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def tracer_taux_echec(resultats, titre_prefixe, seuil=None):
    """Graphique du taux d'echec technique (deja imprime par taux_echec_technique/
    rapport_metriques) -- barre unique, rouge si au-dessus du seuil preenregistre."""
    taux = taux_echec_technique(resultats)
    seuil = SEUIL_ECHEC_TECHNIQUE_MAX if seuil is None else seuil
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.barh([""], [taux * 100], color=("#D55E00" if taux > seuil else "#009E73"))
    ax.axvline(seuil * 100, color="#767676", linestyle="--", label=f"seuil {seuil:.0%}")
    ax.set_xlim(0, max(seuil * 200, taux * 120, 5))
    ax.set_xlabel("Taux d'echec technique (%)")
    ax.set_title(f"{titre_prefixe} -- taux d'echec technique : {taux:.1%}")
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout(); plt.show()


def tracer_rapport_complet(resultats, titre_prefixe):
    """Version graphique du rapport complet (taux d'echec, precision/recall/F1 par
    classe, matrice de confusion, accuracy par langue AVEC IC95% par document,
    accuracy globale AVEC IC95%, diagramme de fiabilite) -- en complement, jamais
    en remplacement, des fonctions texte rapport_metriques/calculer_calibration/
    bootstrap_accuracy_cluster deja appelees juste avant dans le notebook. Le
    detail par classe et la matrice de confusion recalculent classification_report
    en mode dictionnaire a partir des MEMES predictions reelles deja produites
    (aucune nouvelle donnee, aucun nouveau calcul de fond -- seulement une sortie
    structuree au lieu d'un texte, pour pouvoir la tracer)."""
    tracer_taux_echec(resultats, titre_prefixe)
    valides = _valides(resultats)
    if valides.empty:
        print(f"[{titre_prefixe}] aucune ligne valide -- pas d'autre graphique possible.")
        return

    _rapport_dict = classification_report(valides["label_vrai"], valides["verdict_predit"],
                                           output_dict=True, zero_division=0)
    _classes = [c for c in _rapport_dict if c not in ("accuracy", "macro avg", "weighted avg")]
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(_classes)), 4))
    x = np.arange(len(_classes)); w = 0.25
    for i, metrique in enumerate(["precision", "recall", "f1-score"]):
        ax.bar(x + (i - 1) * w, [_rapport_dict[c][metrique] for c in _classes], width=w,
               label=metrique, color=_PALETTE_RESULTATS[i])
    ax.set_xticks(x); ax.set_xticklabels(_classes, rotation=10)
    ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax.set_title(f"{titre_prefixe} -- precision/recall/F1 par classe (n={len(valides)})")
    plt.tight_layout(); plt.show()

    _labels_ordre = sorted(set(valides["label_vrai"]) | set(valides["verdict_predit"]))
    _matrice = confusion_matrix(valides["label_vrai"], valides["verdict_predit"], labels=_labels_ordre)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(_matrice, annot=True, fmt="d", cmap="Blues", xticklabels=_labels_ordre,
                yticklabels=_labels_ordre, cbar_kws={"label": "nombre de claims"}, ax=ax)
    ax.set_xlabel("Verdict predit"); ax.set_ylabel("Label reel")
    ax.set_title(f"{titre_prefixe} -- matrice de confusion (hors echecs techniques)")
    plt.tight_layout(); plt.show()

    _lignes_langue = []
    for _lg, _g in valides.groupby("langue"):
        _a, _b, _h = bootstrap_accuracy_cluster(_g)
        _lignes_langue.append((_lg, _a, _b, _h, len(_g)))
    _df_lg = pd.DataFrame(_lignes_langue, columns=["langue", "accuracy", "ic_bas", "ic_haut", "n"]).sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(6.5, max(3, 0.45 * len(_df_lg))))
    ax.barh(_df_lg["langue"], _df_lg["accuracy"],
            xerr=[_df_lg["accuracy"] - _df_lg["ic_bas"], _df_lg["ic_haut"] - _df_lg["accuracy"]],
            color=_PALETTE_RESULTATS[0], capsize=3)
    for i, (_a, _n) in enumerate(zip(_df_lg["accuracy"], _df_lg["n"])):
        ax.text(min(_a + 0.03, 1.02), i, f"n={_n}", va="center", fontsize=8, color="#767676")
    ax.set_xlim(0, 1.15); ax.set_xlabel("Accuracy")
    ax.set_title(f"{titre_prefixe} -- accuracy par langue, IC95% par document")
    plt.tight_layout(); plt.show()

    _a, _b, _h = bootstrap_accuracy_cluster(resultats)
    fig, ax = plt.subplots(figsize=(3, 4))
    ax.bar([titre_prefixe], [_a], yerr=[[_a - _b], [_h - _a]], capsize=6, color=_PALETTE_RESULTATS[0], width=0.5)
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy globale\nIC95% par document : [{_b:.1%} - {_h:.1%}]")
    plt.tight_layout(); plt.show()

    _calib = calculer_calibration(resultats)
    if not _calib.empty:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#767676", label="calibration parfaite")
        ax.scatter(_calib["confiance_moyenne"], _calib["accuracy_observee"], s=_calib["n"] * 3,
                   color=_PALETTE_RESULTATS[0], alpha=0.8, label="bins observes")
        ax.set_xlabel("Confiance moyenne"); ax.set_ylabel("Accuracy observee")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{titre_prefixe} -- diagramme de fiabilite")
        ax.legend(frameon=False)
        plt.tight_layout(); plt.show()


def tracer_retrieval(res_retrieval, titre_prefixe):
    """Graphique Doc-Hit/Evidence-Hit et MRR par langue, FAISS vs apres reranking --
    en complement des impressions texte de rapport_retrieval/rapport_retrieval_ouvert."""
    if res_retrieval is None or res_retrieval.empty:
        print(f"[{titre_prefixe}] pas de resultat de retrieval a tracer.")
        return
    if "doc_hit_faiss" in res_retrieval.columns:
        _col_f, _col_r, _label = "doc_hit_faiss", "doc_hit_rerank", "Doc-Hit"
        _col_mrr_f, _col_mrr_r = "rr_faiss", "rr_rerank"
    else:
        _col_f, _col_r, _label = "hit_at_k_faiss", "hit_at_k_rerank", "Evidence-Hit"
        _col_mrr_f, _col_mrr_r = None, None

    _rr = res_retrieval.groupby("langue")[[_col_f, _col_r]].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(_rr)); w = 0.35
    ax.bar(x - w / 2, _rr[_col_f], width=w, label=f"{_label} (FAISS)", color=_PALETTE_RESULTATS[0])
    ax.bar(x + w / 2, _rr[_col_r], width=w, label=f"{_label} (apres reranking)", color=_PALETTE_RESULTATS[2])
    ax.set_xticks(x); ax.set_xticklabels(_rr.index, rotation=30, ha="right")
    ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax.set_title(f"{titre_prefixe} -- qualite du retrieval par langue")
    plt.tight_layout(); plt.show()

    if _col_mrr_f and _col_mrr_f in res_retrieval.columns:
        _rr_mrr = res_retrieval.groupby("langue")[[_col_mrr_f, _col_mrr_r]].mean()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - w / 2, _rr_mrr[_col_mrr_f], width=w, label="MRR (FAISS)", color=_PALETTE_RESULTATS[0])
        ax.bar(x + w / 2, _rr_mrr[_col_mrr_r], width=w, label="MRR (apres reranking)", color=_PALETTE_RESULTATS[2])
        ax.set_xticks(x); ax.set_xticklabels(_rr_mrr.index, rotation=30, ha="right")
        ax.set_ylim(0, 1.05); ax.legend(frameon=False)
        ax.set_title(f"{titre_prefixe} -- MRR par langue")
        plt.tight_layout(); plt.show()

    # Ajout (2026-10-29, probleme 3 de la revue + demande explicite de graphiques) :
    # contribution PROPRE du reranking a profondeur EGALE (doc_hit_faiss_a_k_final, calcule
    # par rapport_retrieval_ouvert -- derive de rang_faiss, aucun cout supplementaire) et
    # nDCG@k -- seulement si ces colonnes existent.
    if "doc_hit_faiss_a_k_final" in res_retrieval.columns:
        _m_f_k = res_retrieval["doc_hit_faiss_a_k_final"].mean()
        _m_r_k = res_retrieval["doc_hit_rerank"].mean()
        fig, ax = plt.subplots(figsize=(4.5, 4))
        _barres = ax.bar(["FAISS seul\n(a profondeur egale)", "Apres\nreranking"], [_m_f_k, _m_r_k],
                          color=[_PALETTE_RESULTATS[0], _PALETTE_RESULTATS[2]], width=0.55)
        for b, v in zip(_barres, [_m_f_k, _m_r_k]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center", fontweight="bold")
        ax.set_ylim(0, 1.05); ax.set_ylabel("Doc-Hit")
        ax.set_title(f"{titre_prefixe} -- contribution propre du reranking\n"
                      f"(meme profondeur k, gain={_m_r_k - _m_f_k:+.1%})")
        plt.tight_layout(); plt.show()

    if "ndcg_faiss" in res_retrieval.columns:
        _m_ndcg_f = res_retrieval["ndcg_faiss"].mean()
        _m_ndcg_r = res_retrieval["ndcg_rerank"].mean()
        fig, ax = plt.subplots(figsize=(4.5, 4))
        _barres = ax.bar(["FAISS seul", "Apres reranking"], [_m_ndcg_f, _m_ndcg_r],
                          color=[_PALETTE_RESULTATS[0], _PALETTE_RESULTATS[2]], width=0.55)
        for b, v in zip(_barres, [_m_ndcg_f, _m_ndcg_r]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
        ax.set_ylim(0, 1.05); ax.set_ylabel("nDCG")
        ax.set_title(f"{titre_prefixe} -- nDCG (FAISS vs apres reranking)")
        plt.tight_layout(); plt.show()


print("Fonctions graphiques definies : tracer_taux_echec / tracer_rapport_complet / tracer_retrieval.")


# In[41]:


import math

def _proba_hasard_sans_remise(k_tirages: int, nb_succes: int, nb_total: int) -> float:
    """Probabilite exacte (hypergeometrique, SANS remise) d'obtenir au moins un succes en
    k_tirages parmi nb_total elements dont nb_succes sont des succes.

    RAFFINEMENT (audit du 2026-10-12) : l'ancienne formule 1-(1-p)**k supposait un tirage
    AVEC remise (k tirages independants), alors que FAISS tire SANS remise parmi les
    passages indexes -- une approximation dont l'ecart etait negligeable ici (centaines de
    passages par langue contre k=15-3) mais pas exacte. math.comb(n, k) renvoie 0 si k > n
    (documente), donc le cas nb_total - nb_succes < k_tirages (impossible d'eviter tous les
    succes) renvoie correctement une probabilite de 1."""
    if nb_total <= 0 or nb_succes <= 0:
        return 0.0
    if nb_succes >= nb_total or k_tirages >= nb_total:
        return 1.0
    return 1.0 - math.comb(nb_total - nb_succes, k_tirages) / math.comb(nb_total, k_tirages)


def _moyenne_ic_cluster(valeurs, groupes, n_boot=None, seed=None):
    """Moyenne et IC95% par rééchantillonnage des DOCUMENTS (clusters)."""
    n_boot = n_boot or N_BOOTSTRAP; seed = SEED_GLOBAL if seed is None else seed
    v = pd.Series(np.asarray(valeurs, dtype=float)); g = pd.Series(np.asarray(groupes))
    par_doc = v.groupby(g).agg(["sum", "count"]); s, n = par_doc["sum"].to_numpy(), par_doc["count"].to_numpy()
    tir = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    m = s[tir].sum(axis=1) / n[tir].sum(axis=1)
    return float(s.sum() / n.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def rapport_retrieval_ouvert(df_eval, n_claims=None, k_faiss=NB_CANDIDATS_INITIAUX, k_final=NB_DOCS_FINAUX, seed=SEED_GLOBAL):
    """Doc-Hit@k / MRR / hasard, par langue, avec IC par document. n_claims : sous-échantillon déterministe (coût GPU du reranker)."""
    assert KB_MODE == "corpus_ouvert", "rapport_retrieval_ouvert n'a de sens qu'en mode corpus_ouvert"
    if n_claims is not None and n_claims < len(df_eval):
        df_eval = df_eval.sample(n_claims, random_state=seed)
    lignes = []
    for langue in LANGUES_CORPUS:
        cc = f"{langue}_claim"
        if cc not in df_eval.columns: continue
        metas = kb.index_par_langue[langue].metadonnees
        compte = pd.Series([str(m.get("instance_id")) for m in metas]).value_counts(); total = int(compte.sum())
        for _, l in df_eval.dropna(subset=[cc]).iterrows():
            requete, cible = str(l[cc]), str(l["instance_id"])
            cands = kb.rechercher(langue=langue, requete=requete, k=k_faiss)
            ids_f = [str(c["metadata"].get("instance_id")) for c in cands]
            rer = reranker_documents(requete, [dict(c) for c in cands], k=k_final)
            ids_r = [str(c["metadata"].get("instance_id")) for c in rer]
            rf = ids_f.index(cible) + 1 if cible in ids_f else 0
            rr = ids_r.index(cible) + 1 if cible in ids_r else 0
            nb_succes_cible = int(compte.get(cible, 0))
            lignes.append({"langue": langue, "id": l.get("id"), "instance_id": cible, "rang_faiss": rf, "rang_rerank": rr,
                           "hasard_faiss": _proba_hasard_sans_remise(k_faiss, nb_succes_cible, total),
                           "hasard_rerank": _proba_hasard_sans_remise(k_final, nb_succes_cible, total)})
    res = pd.DataFrame(lignes)
    res["doc_hit_faiss"] = (res["rang_faiss"] > 0).astype(float); res["doc_hit_rerank"] = (res["rang_rerank"] > 0).astype(float)
    res["rr_faiss"] = np.where(res["rang_faiss"] > 0, 1.0 / np.maximum(res["rang_faiss"], 1), 0.0)
    res["rr_rerank"] = np.where(res["rang_rerank"] > 0, 1.0 / np.maximum(res["rang_rerank"], 1), 0.0)
    # CORRECTIF (2026-10-29, point 3 de l'audit externe) : Doc-Hit@k_faiss (FAISS seul) et
    # Doc-Hit@k_final (apres reranking) sont a des profondeurs DIFFERENTES par construction
    # (le reranker ne voit que les k_faiss candidats de FAISS et en retient k_final) -- ce
    # n'est pas une erreur, mais cela ne permet pas d'isoler la contribution PROPRE du
    # reranking. On ajoute donc la meme mesure a profondeur EGALE (k_final), calculee a partir
    # de rang_faiss déjà disponible (AUCUN appel supplementaire, cout nul) : doc_hit_faiss
    # (le document pertinent etait-il deja dans les k_final PREMIERS resultats de FAISS,
    # avant tout reranking ?). La difference avec doc_hit_rerank isole ce que le reranking
    # change reellement, independamment de l'ecart k_faiss/k_final.
    res["doc_hit_faiss_a_k_final"] = ((res["rang_faiss"] > 0) & (res["rang_faiss"] <= k_final)).astype(float)
    # nDCG@k (avec un seul document pertinent par requete, equivalent a 1/log2(rang+1) si
    # trouve dans les k premiers, 0 sinon -- l'IDCG est 1 car le classement ideal placerait
    # l'unique document pertinent en rang 1). Demande explicitement par l'audit externe ; avec
    # un seul document pertinent par requete, Recall@k == Doc-Hit@k (meme grandeur, deux noms)
    # et nDCG@k n'apporte pas d'information independante de MRR, mais est rapporte pour
    # repondre explicitement au point souleve.
    res["ndcg_faiss"] = np.where(res["rang_faiss"] > 0, 1.0 / np.log2(res["rang_faiss"] + 1), 0.0)
    res["ndcg_rerank"] = np.where(res["rang_rerank"] > 0, 1.0 / np.log2(res["rang_rerank"] + 1), 0.0)
    print(f"=== Doc-Hit@{k_faiss} (FAISS) / Doc-Hit@{k_final} (après reranking) / MRR, par langue ===")
    print(res.groupby("langue")[["doc_hit_faiss", "doc_hit_rerank", "rr_faiss", "rr_rerank", "hasard_faiss", "hasard_rerank"]].mean().round(3).to_string())
    print(f"\n{res['instance_id'].nunique()} documents, {res['id'].nunique()} claims distincts, {len(res)} requêtes (claim x langue)")
    print("[rappel terminologie] avec un seul document pertinent par requete : Doc-Hit@k == Recall@k.")
    for nom in ["doc_hit_faiss", "doc_hit_rerank", "rr_faiss", "rr_rerank"]:
        m, b, h = _moyenne_ic_cluster(res[nom], res["instance_id"]); print(f"  {nom:15s}: {m:.3f}  [IC95% par document {b:.3f} - {h:.3f}]")
    print(f"  hasard FAISS@{k_faiss}: {res['hasard_faiss'].mean():.3f} | hasard @{k_final}: {res['hasard_rerank'].mean():.3f}")
    _m_f_k, _, _ = _moyenne_ic_cluster(res["doc_hit_faiss_a_k_final"], res["instance_id"])
    _m_r_k, _, _ = _moyenne_ic_cluster(res["doc_hit_rerank"], res["instance_id"])
    print(f"\n=== Contribution propre du reranking, a profondeur EGALE (k={k_final}) ===")
    print(f"  Doc-Hit@{k_final} FAISS seul (avant reranking) : {_m_f_k:.3f}")
    print(f"  Doc-Hit@{k_final} apres reranking              : {_m_r_k:.3f}")
    print(f"  Gain propre du reranking (profondeur egale)    : {_m_r_k - _m_f_k:+.3f}")
    _m_ndcg_f, _, _ = _moyenne_ic_cluster(res["ndcg_faiss"], res["instance_id"])
    _m_ndcg_r, _, _ = _moyenne_ic_cluster(res["ndcg_rerank"], res["instance_id"])
    print(f"  nDCG@{k_faiss} FAISS : {_m_ndcg_f:.3f}  |  nDCG@{k_final} apres reranking : {_m_ndcg_r:.3f}")
    return res


# In[42]:


print("Diagnostic retrieval 'developpement' retire (plus de jeu de validation) -- "
      "voir le diagnostic sur le TEST en section 10.")


# ## 11. RAG tool (`@tool rechercher_connaissances`)

# In[43]:


SEUIL_ACTIVATION_REPLI_CROSS_LINGUE = SEUIL_CONFIANCE_RERANK  # meme seuil que [NOTE CONFIANCE FAIBLE]


def _meilleur_score_rerank(documents: List[dict]) -> float:
    return max((d.get("score_rerank", 0.0) for d in documents), default=0.0)


@tool
def rechercher_connaissances(langue: str, requete: str) -> str:
    """Cherche des documents de sante fiables (OMS, etc.) dans la base de
    connaissances, pour verifier une affirmation. Peut etre appele plusieurs
    fois avec des reformulations differentes si les premiers resultats sont
    insuffisants ou de faible confiance (signale explicitement dans le
    contexte retourne).

    Repli cross-lingue (amelioration architecturale) : si la recherche dans la
    langue detectee reste sous SEUIL_ACTIVATION_REPLI_CROSS_LINGUE meme apres
    reformulation par l'agent, complete avec les meilleurs passages de l'index
    pivot (anglais, le plus dense), explicitement etiquetes comme tels -- jamais
    traduits vers la langue source (AfriNLLB, section 13 ter, n'est pas fiable
    sur le twi/igbo, justement les langues ou ce repli est le plus utile ; le LLM
    gpt-oss-120b est suppose a l'aise en anglais et peut raisonner directement
    sur cette evidence pivot). Cible en particulier le twi, la langue la moins
    bien couverte par CommonLingua (section 13 bis).

    Args:
        langue: Langue dans laquelle chercher (une des langues du corpus).
        requete: La requete ou l'affirmation a rechercher, dans cette langue.
    """
    langue_normalisee = str(langue).strip().lower()
    candidats = kb.rechercher(langue=langue_normalisee, requete=requete, k=NB_CANDIDATS_INITIAUX)
    meilleurs_documents = reranker_documents(requete, candidats, k=NB_DOCS_FINAUX)

    if (
        langue_normalisee != LANGUE_PIVOT
        and langue_normalisee in LANGUE_VERS_FLORES
        and _meilleur_score_rerank(meilleurs_documents) < SEUIL_ACTIVATION_REPLI_CROSS_LINGUE
    ):
        candidats_pivot = kb.rechercher(langue=LANGUE_PIVOT, requete=requete, k=NB_CANDIDATS_INITIAUX)
        meilleurs_pivot = reranker_documents(requete, candidats_pivot, k=NB_DOCS_FINAUX)
        for doc in meilleurs_pivot:
            meta = {**doc.get("metadata", {}), "repli_cross_lingue": f"passage en {LANGUE_PIVOT} (confiance faible en {langue_normalisee})"}
            meilleurs_documents.append({**doc, "metadata": meta})
        meilleurs_documents = sorted(
            meilleurs_documents, key=lambda d: d.get("score_rerank", 0.0), reverse=True
        )[:NB_DOCS_FINAUX]

    return construire_contexte(meilleurs_documents, budget_tokens=BUDGET_TOKENS_CONTEXTE)

print("Outil rechercher_connaissances OK (avec repli cross-lingue sur confiance faible)")


# ## 12. OpenRouter LLM
# 
# Requires `OPENROUTER_API_KEY` in the environment (Kaggle secret, see section 0).

# In[44]:


class VerdictOutput(BaseModel):
    """Schema du verdict. Remplace l'ancien mode 'JSON strict' en texte
    libre (llm_json + model_kwargs response_format json_object + json.loads
    manuel) par une sortie garantie conforme au schema (with_structured_output).
    """
    verdict: Literal["supports", "refutes", "Not_Enough_Information"]
    # CORRECTIF (2026-10-21, demande explicite de l'auteur) : `confiance`
    # rendu optionnel (defaut None), observe en production sur le chemin
    # texte libre (_parser_verdict, section 12 -- pas de schema impose
    # cote serveur ici) : le modele omet parfois ce champ tout en
    # produisant un verdict/justification par ailleurs parfaitement
    # exploitables. Avant ce correctif, cette omission SEULE invalidait
    # tout le verdict (ValidationError -> "erreur"), jetant une
    # classification valide a la poubelle et biaisant le taux d'echec
    # technique pour un defaut mineur n'affectant que la calibration.
    # confiance=None est ensuite exclu de calculer_calibration (deja un
    # .dropna(subset=["confiance"]) existant, section 17) sans affecter
    # rapport_metriques/classification_report/confusion_matrix, qui ne
    # dependent jamais de confiance -- seule la calibration perd ce point,
    # pas la classification elle-meme.
    confiance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    comparaison_claim_evidence: str
    preuves_contradictoires: bool


class LangueOutput(BaseModel):
    """Schema de la detection de langue (fallback LLM de noeud_orchestrateur)."""
    langue: str
    est_multilingue: bool


def _extraire_texte_llm(contenu) -> str:
    """Normalise le .content d'une reponse LLM en string. La plupart des
    fournisseurs (Groq/OpenAI-compatible) renvoient deja une string, mais ce
    projet a bascule plusieurs fois de fournisseur (Cerebras -> Groq ->
    Gemini -> Groq, voir section 6) et certains (ex: Gemini) renvoient parfois
    une liste de blocs -- normaliser une fois ici evite de reintroduire ce
    bug a chaque futur changement de fournisseur.
    """
    if isinstance(contenu, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in contenu
        )
    return contenu


def _nettoyer_json_llm(contenu: str) -> str:
    """Retire les eventuelles balises markdown (```json ... ```) autour d'un
    JSON produit par le LLM, malgre la consigne explicite de ne pas en
    mettre (PROMPT_AGENT_VERIFICATION) -- certains modeles les ajoutent quand
    meme par habitude de formatage."""
    texte = contenu.strip()
    if texte.startswith("```"):
        texte = texte.split("\n", 1)[-1]  # retire la ligne ```json ou ```
        if texte.rstrip().endswith("```"):
            texte = texte.rstrip()[:-3]
    return texte.strip()


_ECHAPPEMENTS_JSON_VALIDES = set('"\\/bfnrtu')


def _reparer_echappements_invalides(texte: str) -> str:
    """CORRECTIF (2026-10-20, demande explicite de l'auteur -- diagnostic
    confirme par reproduction isolee : json.loads('{"a": "l\\'exemple"}')
    leve bien 'Invalid \\escape', meme erreur que celle observee en
    production) : le modele ecrit sa justification (comparaison_claim_evidence)
    en FRANCAIS, langue riche en apostrophes/elisions (l'evidence, n'est,
    qu'il, s'agit...). En JSON ecrit "a la main" (ce chemin, pas de
    with_structured_output possible ici -- voir _parser_verdict), le modele
    echappe parfois l'apostrophe par reflexe (\\' -- valide en Python/JS)
    alors que JSON n'autorise QUE \\" \\\\ \\/ \\b \\f \\n \\r \\t \\u comme
    echappements valides -- toute autre sequence \\X casse json.loads avec
    "Invalid \\escape", meme si le reste du JSON est parfaitement forme.
    Repare ce cas precis avant le parsing (retire le backslash en trop, GARDE
    le caractere d'origine) sans jamais toucher aux echappements deja valides
    (\\n, \\", \\\\...) -- aucun changement de la logique de verdict/jugement,
    uniquement une tolerance de parsing supplementaire. Si le JSON reste
    malforme pour une AUTRE raison (guillemet non echappe, reponse tronquee),
    le fallback "erreur" existant plus bas s'applique toujours, inchange."""
    resultat = []
    i, n = 0, len(texte)
    while i < n:
        c = texte[i]
        if c == "\\" and i + 1 < n and texte[i + 1] not in _ECHAPPEMENTS_JSON_VALIDES:
            resultat.append(texte[i + 1])  # retire le backslash invalide, garde le caractere
            i += 2
            continue
        resultat.append(c)
        i += 1
    return "".join(resultat)


def _parser_verdict(contenu) -> dict:
    """Parse defensif du JSON produit par l'agent tool-calling (chemin
    normal de noeud_finaliser, section 14). Ce modele est lie a un outil
    (llm_avec_outils) : on ne peut pas lui appliquer with_structured_output
    en plus du tool binding, donc son JSON final reste garanti uniquement
    par la consigne textuelle du prompt (PROMPT_AGENT_VERIFICATION, section
    13 ter). En cas de JSON invalide/incomplet, fallback plutot que crash.
    """
    contenu = _nettoyer_json_llm(_extraire_texte_llm(contenu))
    contenu = _reparer_echappements_invalides(contenu)  # CORRECTIF 2026-10-20 (voir ci-dessus)
    try:
        resultat = VerdictOutput.model_validate(json.loads(contenu)).model_dump()
        if resultat.get("confiance") is None:
            # Verdict/justification exploitables, seule la confiance manque
            # (voir VerdictOutput ci-dessus) -- PAS le fallback "erreur" :
            # juste un avertissement informatif, le verdict est conserve.
            print("[avertissement] champ 'confiance' absent de la reponse du modele "
                  "-- verdict et justification conserves, ce point sera exclu "
                  "uniquement de calculer_calibration (pas de rapport_metriques).")
        return resultat
    except (json.JSONDecodeError, ValidationError) as erreur:
        print(f"[avertissement] JSON du verdict invalide, fallback applique : {erreur}")
        # "erreur", PAS "Not_Enough_Information" : un JSON invalide est un echec
        # technique de parsing/inference, pas un jugement du modele sur les
        # preuves -- le confondre avec NEI biaiserait cette classe dans
        # rapport_metriques (section 17). Meme convention que le label
        # "erreur" deja utilise par _evaluer_une_ligne pour les echecs
        # d'invocation du graphe (rate-limit, timeout, etc.).
        return {
            "verdict": "erreur",
            "confiance": 0.0,
            "comparaison_claim_evidence": None,
            "preuves_contradictoires": False,
        }


# max_tokens fixe explicitement : sans lui, la limite par defaut de certains hebergeurs
# peut tronquer la reponse avant la fin (notamment sur openai/gpt-oss-120b, un modele de
# "raisonnement" dont les tokens de reflexion internes consomment une partie du budget de
# sortie avant la reponse finale visible). 2048 pour le chemin "chaud"
# (llm/llm_avec_outils/llm_langue_structure, appele a chaque etape pour chaque claim),
# 4096 pour le seul chemin "verdict force" (noeud_finaliser, section 14 -- rare : un claim
# par echec de resolution dans MAX_APPELS_OUTIL recherches, prompt plus long). Valeurs
# calibrees a l'origine sur l'hebergement direct Groq de gpt-oss-120b (bug
# json_validate_failed observe en production a 2048 insuffisant sur ce seul chemin) --
# conservees comme point de depart raisonnable via OpenRouter.

# --- Fournisseur LLM : OpenRouter (CORRECTIF 2026-11-04, demande explicite -- carte
# bancaire acceptee, Groq et Gemini retires, notebook desormais OpenRouter UNIQUEMENT) ---
# MEME modele que l'ancien hebergement direct Groq (MODEL, section 2, "openai/gpt-oss-120b")
# -- seul l'hebergeur change, via OpenRouter (paiement par token, pas de plafond journalier
# fixe une fois le credit charge).
#
# ATTENTION (risque technique reel, A TESTER sur UN SEUL claim avant un run complet) :
# method="json_schema", strict=True (ci-dessous) est documente comme supporte par l'API
# Structured Output NATIVE de GROQ specifiquement pour gpt-oss-120b/20b. OpenRouter peut
# router vers un AUTRE hebergeur du meme modele (Cerebras, Fireworks, Together,
# DeepInfra...) dont le support de ce mode strict n'est pas garanti identique. Si
# with_structured_output leve une erreur via OpenRouter, repli possible en changeant
# method="json_schema" -> method="function_calling" (defaut moins strict, plus largement
# supporte) sur les deux appels concernes plus bas.
# CORRECTIF (2026-11-04, bug reel observe en production sur Kaggle -- "cannot import name
# '_get_tracer_project' from 'langchain_core.tracers.context'" sur ~98% des lignes du test) :
# le fallback pip ci-dessous installait langchain-openai SEUL, sans mettre a jour
# langchain-core -- Kaggle preinstalle une version de langchain-core trop ancienne pour la
# version de langchain-openai recuperee (incompatibilite de versions entre les deux
# packages, PAS un probleme de cle/credits/compte OpenRouter : cette erreur est levee cote
# Python, AVANT le moindre appel reseau -- aucun credit OpenRouter consomme par ces echecs).
# Les deux packages sont maintenant installes/mis a jour ENSEMBLE (-U sur langchain-core
# aussi) pour rester compatibles entre eux.
#
# IMPORTANT -- si ce fallback pip s'execute (langchain_openai absent au depart du run) :
# relancer seulement cette cellule (ou la cellule de test) APRES coup ne suffit PAS a
# corriger un noyau deja demarre, car langchain_core est deja importe en memoire plus haut
# (section 2, avant ce pip install tardif). Apres toute mise a jour de ces packages, il faut
# "Restart & Run All" (redemarrer le noyau Kaggle puis tout relancer depuis le debut) --
# sans ce redemarrage, le noyau continue a utiliser l'ancienne version deja chargee et
# l'erreur revient identique.
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    import subprocess, sys
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "langchain-core", "langchain-openai"],
        check=True,
    )
    from langchain_openai import ChatOpenAI

assert os.environ.get("OPENROUTER_API_KEY"), (
    "OPENROUTER_API_KEY absente -- voir section 0 (secrets)."
)


def _nom_modele_llm(llm_obj):
    """Nom du modele porte par le client LLM actif -- ChatOpenAI expose .model_name.
    Utilise par le garde-fou "LLM actif inattendu" (section 17) avant le test final."""
    return getattr(llm_obj, "model_name", None)


def _nouveau_llm(max_tokens, **kwargs):
    return ChatOpenAI(
        model=MODEL, temperature=0, max_tokens=max_tokens,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"], **kwargs,
    )


print(f"Fournisseur LLM : OpenRouter (modele {MODEL}).")

llm = _nouveau_llm(2048)
llm_avec_outils = llm.bind_tools([rechercher_connaissances], parallel_tool_calls=False)

# Sorties structurees : method="json_schema" (API Structured Output NATIVE, plutot qu'un
# tool-call force) -- necessaire sur openai/gpt-oss-120b/20b : avec la methode par defaut,
# ces modeles ignorent parfois l'obligation d'appel d'outil et repondent en texte libre.
# strict=True n'est documente comme supporte que pour ces deux modeles (voir ATTENTION
# ci-dessus sur le risque specifique a OpenRouter).
llm_langue_structure = llm.with_structured_output(LangueOutput, method="json_schema", strict=True)

# Instance SEPAREE (pas `llm`) : max_tokens=4096, reservee au seul chemin "verdict force"
# de noeud_finaliser (section 14).
llm_base_verdict_force = _nouveau_llm(4096)
llm_verdict_structure = llm_base_verdict_force.with_structured_output(VerdictOutput, method="json_schema", strict=True)

# Filet de secours pour llm_verdict_structure (noeud_finaliser, section 14, chemin "verdict
# force") : mode JSON "brut" OpenAI-compatible (response_format json_object) -- reutilise
# le parseur defensif deja ecrit pour l'agent avec outils (_parser_verdict, section 12).
llm_verdict_json_fallback = _nouveau_llm(
    4096, model_kwargs={"response_format": {"type": "json_object"}},
)

# Traduction finale : NLLB-200/AfriNLLB (section 13 ter) -- modele de traduction DEDIE, pas
# un LLM generaliste, sans lien avec le choix de fournisseur ci-dessus.
print(f"LLMs OpenRouter initialises (sorties structurees pour langue + verdict -- traduction geree par NLLB-200/AfriNLLB, section 13 ter)")


# ## 13. Heuristic language detection (CommonLingua) + LLM escalation

# In[45]:


from huggingface_hub import hf_hub_download

# CommonLingua (Pleias / GSMA, "AI Language Models in Africa, by Africa, for
# Africa", avril 2026) : modele de detection de langue open source, entraine
# specifiquement pour bien couvrir les langues africaines (61 langues
# africaines parmi 334 au total). On le prefere a langid (modele generaliste
# entraine majoritairement sur des langues a forte ressource, avec une
# couverture non garantie -- voire une confusion frequente -- sur ce terrain,
# comme le documente l'annonce de CommonLingua) pour un perimetre
# Afrique de l'Ouest + anglais comme celui de ce memoire.
# https://huggingface.co/PleIAs/CommonLingua
_DOSSIER_COMMONLINGUA = "./commonlingua_model"
os.makedirs(_DOSSIER_COMMONLINGUA, exist_ok=True)
for _fichier in ["model.py", "predict.py", "model.pt", "lang2idx.json", "config.json"]:
    hf_hub_download(
        repo_id="PleIAs/CommonLingua",
        filename=_fichier,
        local_dir=_DOSSIER_COMMONLINGUA,
    )

import sys
sys.path.insert(0, _DOSSIER_COMMONLINGUA)
from predict import load as _charger_commonlingua, predict as _predire_commonlingua  # noqa: E402

_modele_commonlingua, _idx2lang_commonlingua, _max_len_commonlingua, _device_commonlingua = (
    _charger_commonlingua(os.path.join(_DOSSIER_COMMONLINGUA, "model.pt"))
)

# Mapping langue du corpus -> code ISO 639-3 utilise par CommonLingua.
#
# Plusieurs langues du corpus sont des macrolangues, ou existent sous
# plusieurs codes 639-3 concurrents selon les jeux d'etiquettes : le twi est
# modelise par sa macrolangue akan ("aka"), le swahili peut apparaitre comme
# macrolangue ("swa") ou comme swahili cotier ("swh"), l'oromo comme
# macrolangue ("orm") ou oromo occidental central ("gaz"). Plutot que de
# parier sur un code, on declare les candidats par ordre de preference et on
# retient le PREMIER reellement present dans le jeu d'etiquettes du modele
# charge -- robuste a un changement de version de CommonLingua.
CANDIDATS_ISO_COMMONLINGUA = {
    "english": ["eng"],
    "wolof": ["wol"],
    "hausa": ["hau"],
    "yoruba": ["yor"],
    "igbo": ["ibo"],
    "twi": ["twi", "aka"],       # twi isole si present, sinon la macrolangue akan
    "swahili": ["swh", "swa"],
    "amharic": ["amh"],
    "oromo": ["gaz", "orm"],
    "shona": ["sna"],
    "zulu": ["zul"],
}

_codes_disponibles_commonlingua = set(_idx2lang_commonlingua.values())

# CORRECTIF (2026-10-29, revue -- probleme #1) : la version precedente ne
# retenait QU'UN SEUL code par langue (le premier candidat present dans le
# modele) et inversait ce mapping unique pour ISO_COMMONLINGUA_VERS_LANGUE.
# Or pour l'oromo, le code retenu etait "gaz" (1er candidat) alors que le
# modele predit en pratique tres majoritairement "orm" sur du vrai texte
# oromo (voir le diagnostic top-3, section 13 bis) -- "orm" n'avait ALORS
# aucune entree dans ISO_COMMONLINGUA_VERS_LANGUE, donc detecter_langue_heuristique
# renvoyait toujours None pour l'oromo en production, forcant inutilement le
# fallback LLM (gaspillage de quota) sur une langue en realite bien
# detectee -- une erreur de CORRESPONDANCE DE CODE, pas une vraie erreur de
# detection. On retient maintenant TOUS les codes candidats valides par
# langue (pas seulement le premier), et on inverse le mapping a partir de
# TOUS ces codes : n'importe quel code candidat reconnu par le modele pour
# une langue retombe desormais sur la bonne langue du corpus.
TOUS_CODES_VALIDES_PAR_LANGUE = {}
LANGUE_VERS_ISO_COMMONLINGUA = {}
langues_non_couvertes = []
for _langue in LANGUES_CORPUS:
    _candidats = CANDIDATS_ISO_COMMONLINGUA.get(_langue, [])
    _codes_valides = [c for c in _candidats if c in _codes_disponibles_commonlingua]
    if not _codes_valides:
        langues_non_couvertes.append(_langue)
    else:
        TOUS_CODES_VALIDES_PAR_LANGUE[_langue] = _codes_valides
        LANGUE_VERS_ISO_COMMONLINGUA[_langue] = _codes_valides[0]  # code "canonique" (affichage/stats)

ISO_COMMONLINGUA_VERS_LANGUE = {
    _code: _langue
    for _langue, _codes in TOUS_CODES_VALIDES_PAR_LANGUE.items()
    for _code in _codes
}

# Rempli empiriquement par la section 13 bis (comparaison langid/CommonLingua
# sur de vrais claims) : une langue y atterrit si son accuracy CommonLingua
# reste sous SEUIL_ACCURACY_DIAGNOSTIC MEME apres la correction de
# correspondance de code ci-dessus -- une vraie incapacite du modele (ex. le
# twi), pas un probleme de mapping. detecter_langue_heuristique (cellule
# suivante) force alors le fallback LLM pour cette langue, meme si un code
# est nominalement configure : "un code est configure" ne veut pas dire
# "la detection est fiable" (point souleve en revue) -- la section 13 bis
# tranche cette question empiriquement, pas cette cellule.
LANGUES_NON_FIABLES_COMMONLINGUA = set()

print(
    f"CommonLingua : {len(LANGUE_VERS_ISO_COMMONLINGUA)}/{len(LANGUES_CORPUS)} "
    f"langues du corpus avec au moins un code configure -> {LANGUE_VERS_ISO_COMMONLINGUA}"
)
print(
    "  (tous les codes candidats retenus pour le mapping retour, pas seulement "
    f"le canonique ci-dessus) : {TOUS_CODES_VALIDES_PAR_LANGUE}"
)
print(
    "  NB : 'configure' signifie seulement qu'un code existe dans le modele -- la "
    "fiabilite reelle par langue est verifiee empiriquement en section 13 bis "
    "(LANGUES_NON_FIABLES_COMMONLINGUA sera mis a jour en consequence)."
)
if langues_non_couvertes:
    print(
        "ATTENTION -- langues du corpus non couvertes par CommonLingua : "
        f"{langues_non_couvertes}. Pour ces langues, detecter_langue_heuristique "
        "renverra toujours None et la detection passera systematiquement par "
        "le fallback LLM (noeud_orchestrateur)."
    )


# In[46]:


def detecter_langue_heuristique(message: str) -> Optional[Tuple[str, bool]]:
    """Detection heuristique rapide (sans appel LLM), via CommonLingua
    (Pleias/GSMA) -- voir la cellule de chargement ci-dessus pour la
    couverture reelle des langues du corpus et le mapping twi -> aka."""
    texte_nettoye = message.replace("\n", " ").strip()
    if not texte_nettoye:
        return None

    classement = _predire_commonlingua(
        _modele_commonlingua, [texte_nettoye], _idx2lang_commonlingua,
        _max_len_commonlingua, _device_commonlingua, top_k=2,
    )[0]
    iso_top1, score_top1 = classement[0]
    score_top2 = classement[1][1] if len(classement) > 1 else 0.0

    langue_top1 = ISO_COMMONLINGUA_VERS_LANGUE.get(iso_top1)

    if langue_top1 is None:
        return None
    # CORRECTIF (2026-10-29, revue -- probleme #1) : une langue peut avoir un
    # code CommonLingua nominalement configure (cellule precedente) mais
    # rester empiriquement non fiable (verifie en section 13 bis, ex. le
    # twi, ou le modele ne predit jamais le bon code meme en top-3) -- on
    # force alors le fallback LLM plutot que de faire confiance a une
    # detection jamais validee sur ce corpus.
    if langue_top1 in LANGUES_NON_FIABLES_COMMONLINGUA:
        return None
    if score_top1 < SEUIL_CONFIANCE_HEURISTIQUE:
        return None
    if (score_top1 - score_top2) < SEUIL_ECART_AMBIGU:
        return None

    return (langue_top1, False)

print("detecter_langue_heuristique OK (CommonLingua)")


# ## 13 ter. Final translation (AfriNLLB)
# 
# Dedicated translation model (encoder-decoder), not a general-purpose LLM: AfriNLLB (like the NLLB-200 it derives from) cannot "refuse" or "ignore" the target language the way an instructable LLM can -- the output language is forced via `forced_bos_token_id`. Replaces `llm_traducteur` (Groq), which produced empty responses for Wolof (see earlier diagnostic), and replaces the base NLLB-200 with AfriNLLB, fine-tuned specifically on African languages (gains measured on FLORES). See the note on Igbo/Twi in section 2 (MODELE_NLLB).

# In[47]:


from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import gc

# CORRECTIF OOM GPU (2026-10-28, trace Kaggle reelle : "CUDA out of memory ... 14.55 GiB
# memory in use" sur ce .to(_device_modeles)) : a ce stade, bge-m3 (embeddings) ET le reranker
# (sections 5-6, ~560-570M parametres chacun en fp32) sont deja residents sur le meme GPU T4
# (14.56 GiB au total). Deux precautions, inoffensives si la memoire etait deja suffisante :
#  1. On vide le cache CUDA avant de charger -- evite d'empiler la memoire d'une tentative
#     precedente ratee sur CETTE cellule (si elle a deja echoue une fois dans ce kernel sans
#     redemarrage, l'objet modele partiellement charge reste parfois alloue meme apres l'echec).
#  2. AfriNLLB est charge en float16 sur GPU (perte de precision negligeable pour de la
#     traduction, memoire quasi divisee par 2) -- reste en float32 sur CPU (float16 n'y apporte
#     aucun gain de vitesse).
# Si l'OOM persiste malgre ce correctif : redemarrer le kernel (Kaggle : Session > Restart &
# Clear Cell Outputs) puis "Run All" une seule fois sans relancer de cellule GPU isolement --
# c'est la cause la plus frequente de ce type d'erreur, pas une fuite dans ce code.
if _device_modeles == "cuda":
    gc.collect()
    torch.cuda.empty_cache()

_tokenizer_nllb = AutoTokenizer.from_pretrained(MODELE_NLLB)
_modele_nllb = AutoModelForSeq2SeqLM.from_pretrained(
    MODELE_NLLB,
    torch_dtype=torch.float16 if _device_modeles == "cuda" else torch.float32,
).to(_device_modeles)
_modele_nllb.eval()


def _traduire_nllb(textes: List[str], langue_cible: str) -> List[str]:
    """Traduit une liste de textes (LANGUE_PIVOT -> langue_cible) via
    AfriNLLB, en un seul batch (pas de marqueurs de bloc necessaires --
    contrairement a un LLM generaliste, AfriNLLB batch nativement plusieurs
    sequences en un seul forward pass).

    A la difference d'un LLM instructable, AfriNLLB ne peut pas "refuser"
    ou repondre vide par manque de couverture : la langue de sortie est
    forcee par forced_bos_token_id. En cas de langue non couverte par le
    mapping LANGUE_VERS_FLORES, on retombe explicitement sur le texte
    source (voir l'avertissement affiche) plutot que de planter.
    """
    code_flores = LANGUE_VERS_FLORES.get(langue_cible)
    if code_flores is None:
        print(
            f"[avertissement] '{langue_cible}' absent de LANGUE_VERS_FLORES "
            f"-- texte non traduit (retourne tel quel en {LANGUE_PIVOT})."
        )
        return list(textes)

    _tokenizer_nllb.src_lang = LANGUE_VERS_FLORES[LANGUE_PIVOT]
    _LIMITE_TOKENS_ENTREE = 512
    # RAFFINEMENT (audit du 2026-10-12) : le tokenizer tronquait silencieusement au-dela de
    # _LIMITE_TOKENS_ENTREE. Sans consequence pour l'usage actuel (VERDICT/JUSTIFICATION/
    # SOURCE, toujours courts), mais une troncature silencieuse deviendrait un piege si
    # cette fonction est reutilisee pour un texte plus long (ex. extrait FakeCovid) -- on
    # avertit explicitement plutot que de laisser couper sans le dire.
    for _texte in textes:
        _nb_tokens_texte = len(_tokenizer_nllb(_texte, truncation=False)["input_ids"])
        if _nb_tokens_texte > _LIMITE_TOKENS_ENTREE:
            print(f"[avertissement] _traduire_nllb : texte de {_nb_tokens_texte} tokens "
                  f"tronque a {_LIMITE_TOKENS_ENTREE} avant traduction -- "
                  f"{_texte[:80]!r}...")
    entrees = _tokenizer_nllb(
        list(textes), return_tensors="pt", padding=True, truncation=True,
        max_length=_LIMITE_TOKENS_ENTREE,
    ).to(_device_modeles)
    id_langue_cible = _tokenizer_nllb.convert_tokens_to_ids(code_flores)

    # CORRECTIF (P4 de l'audit, 2026-09-11) : repetition_penalty et
    # no_repeat_ngram_size etaient absents -- cause du bug de repetition
    # degeneree observe dans la demo wolof (cellule ci-dessous : "wallu"
    # repete ~200 fois dans la JUSTIFICATION traduite). Ce bug etait
    # invisible dans les metriques de la section 17 car inclure_explication=
    # False pendant l'evaluation de masse (le noeud de traduction n'est
    # jamais execute). Valeurs de depart standard pour NLLB, A VALIDER :
    # relancer la demo + inspecter 3-5 traductions supplementaires dans
    # d'autres langues ; si le texte parait incoherent, baisser
    # repetition_penalty vers 1.15-1.2 plutot que 1.3.
    with torch.no_grad():
        sorties = _modele_nllb.generate(
            **entrees, forced_bos_token_id=id_langue_cible, max_length=400,
            repetition_penalty=1.3, no_repeat_ngram_size=3,
        )
    return _tokenizer_nllb.batch_decode(sorties, skip_special_tokens=True)


print(f"AfriNLLB charge ({MODELE_NLLB}) sur {_device_modeles}")


# ## 13 bis. Empirical comparison: langid vs CommonLingua on the corpus
# 
# Before locking CommonLingua into the pipeline, the choice is made objective: both detectors are run on a sample of real claims from `health_train.csv` (the corpus's 5 languages + English), and their detection accuracy is compared against the actually known language of each column (ground truth = the claim's original column).

# In[48]:


import langid as _langid_module
from langid.langid import LanguageIdentifier, model as _modele_langid_defaut

# Instance langid dediee a cette comparaison (independante de la production,
# qui n'utilise plus langid depuis les cellules ci-dessus).
_identifieur_langid_comparaison = LanguageIdentifier.from_modelstring(
    _modele_langid_defaut, norm_probs=True
)
_codes_langid_disponibles = set(_identifieur_langid_comparaison.nb_classes)
_codes_langid_couverts = [c for c in ISO_VERS_LANGUE if c in _codes_langid_disponibles]
if _codes_langid_couverts:
    _identifieur_langid_comparaison.set_languages(_codes_langid_couverts)


def _detecter_langid_comparaison(texte: str) -> Optional[str]:
    iso_top1, _score = _identifieur_langid_comparaison.classify(texte)
    return ISO_VERS_LANGUE.get(iso_top1)


def _detecter_commonlingua_comparaison(texte: str) -> Optional[str]:
    # Retourne None pour toute langue hors de ISO_COMMONLINGUA_VERS_LANGUE
    # (langue du corpus non modelisee par CommonLingua) -- compte alors
    # comme une erreur de detection, ce qui est le comportement voulu.
    iso_top1, _score = _predire_commonlingua(
        _modele_commonlingua, [texte], _idx2lang_commonlingua,
        _max_len_commonlingua, _device_commonlingua, top_k=1,
    )[0][0]
    return ISO_COMMONLINGUA_VERS_LANGUE.get(iso_top1)


# Nom de colonne defini une seule fois ici et reutilise partout (boucle + groupby/filtre).
COLONNE_LANGUE = "langue_reelle"

N_ECHANTILLON_PAR_LANGUE = 20

df_train_comparaison = pd.read_csv(FICHIERS_KB[0])  # split train corrige (section 3)

lignes_comparaison = []
langues_ignorees = []
for _langue in LANGUES_CORPUS:
    _colonne_claim = f"{_langue}_claim"
    if _colonne_claim not in df_train_comparaison.columns:
        # Ne devrait plus arriver depuis que LANGUES_CORPUS est detecte dans
        # les CSV (section 2), mais on trace au lieu de sauter en silence.
        langues_ignorees.append(_langue)
        continue
    _claims_disponibles = df_train_comparaison[_colonne_claim].dropna()
    if _claims_disponibles.empty:
        langues_ignorees.append(_langue)
        continue
    _echantillon = _claims_disponibles.sample(
        n=min(N_ECHANTILLON_PAR_LANGUE, len(_claims_disponibles)), random_state=42
    )
    for _claim in _echantillon:
        _pred_langid = _detecter_langid_comparaison(_claim)
        _pred_commonlingua = _detecter_commonlingua_comparaison(_claim)
        lignes_comparaison.append({
            COLONNE_LANGUE: _langue,
            "claim": str(_claim),  # texte complet -- necessaire pour re-soumettre
                                    # les claims mal classes au diagnostic top-3
                                    # ci-dessous ; tronque a l'affichage, pas au stockage
            "langid_predit": _pred_langid,
            "langid_correct": _pred_langid == _langue,
            "commonlingua_predit": _pred_commonlingua,
            "commonlingua_correct": _pred_commonlingua == _langue,
        })

if langues_ignorees:
    print(f"[ignore] aucune donnee exploitable pour : {langues_ignorees}")

# Sans ce garde-fou, une liste vide donnerait un DataFrame SANS AUCUNE
# colonne, et le groupby ci-dessous leverait le meme KeyError -- mais pour
# une cause totalement differente (donnees absentes, pas nom de colonne
# errone). Le message distingue explicitement les deux cas.
if not lignes_comparaison:
    raise ValueError(
        f"Aucun claim collecte pour la comparaison de detecteurs. Verifie que "
        f"{FICHIERS_KB[0]} contient bien les colonnes '{{langue}}_claim' pour les "
        f"langues detectees : {LANGUES_CORPUS}"
    )

df_comparaison_detecteurs = pd.DataFrame(lignes_comparaison)

resume_comparaison_detecteurs = (
    df_comparaison_detecteurs
    .groupby(COLONNE_LANGUE)[["langid_correct", "commonlingua_correct"]]
    .mean()
    .rename(columns={
        "langid_correct": "accuracy_langid",
        "commonlingua_correct": "accuracy_commonlingua",
    })
)
# Renommer la Series AVANT affectation : .loc[] aligne par label de colonne,
# pas par position -- sans ce rename, aucun label de la Series
# (langid_correct/commonlingua_correct) ne correspond aux colonnes deja
# renommees du DataFrame (accuracy_langid/accuracy_commonlingua), et pandas
# remplit la ligne entiere de NaN silencieusement.
resume_comparaison_detecteurs.loc["GLOBAL"] = df_comparaison_detecteurs[
    ["langid_correct", "commonlingua_correct"]
].mean().rename({
    "langid_correct": "accuracy_langid",
    "commonlingua_correct": "accuracy_commonlingua",
})

print(f"Comparaison sur {len(df_comparaison_detecteurs)} claims reels "
      f"({df_comparaison_detecteurs[COLONNE_LANGUE].nunique()} langues du corpus) :")

# Le constat sur langid est calcule, plus affirme : la liste des langues du
# corpus que langid ne peut structurellement PAS predire depend desormais du
# corpus detecte (section 2), pas d'une liste ouest-africaine ecrite en dur.
_langues_hors_langid = sorted(set(LANGUES_CORPUS) - set(ISO_VERS_LANGUE.values()))
if _langues_hors_langid:
    print(
        f"NB : langid.py est entraine sur 97 langues qui n'incluent pas "
        f"{_langues_hors_langid} -- une accuracy de 0.0 sur ces langues n'est donc "
        "pas un echec de detection mais une incapacite structurelle du modele a "
        "les predire, ce qui justifie empiriquement le choix de CommonLingua "
        "plutot qu'une simple preference."
    )
display(resume_comparaison_detecteurs)

# ---- Diagnostic des langues ou CommonLingua echoue ----
#
# Auparavant ce bloc ciblait le twi en dur : c'etait la seule langue en
# echec dans le perimetre a 6 langues. Avec un corpus detecte dans les CSV
# (amharique en ecriture ethiopique, oromo, shona, zulu...), figer une
# langue rendrait le diagnostic aveugle aux autres. On selectionne donc les
# langues sous un seuil d'accuracy, quelles qu'elles soient.
#
# On regarde le TOP-3 predit (pas seulement le top-1) : si le bon code
# apparait en 2e/3e position, l'echec est un probleme d'ambiguite entre
# langues proches ; s'il est totalement absent, c'est une incapacite reelle
# du modele sur cette langue ou ce registre. Les deux appellent des
# conclusions differentes dans le memoire.
SEUIL_ACCURACY_DIAGNOSTIC = 0.80
N_EXEMPLES_DIAGNOSTIC = 3

_accuracy_par_langue = resume_comparaison_detecteurs.drop(index="GLOBAL")["accuracy_commonlingua"]
_langues_en_echec = _accuracy_par_langue[_accuracy_par_langue < SEUIL_ACCURACY_DIAGNOSTIC]

if _langues_en_echec.empty:
    print(f"\nAucune langue sous {SEUIL_ACCURACY_DIAGNOSTIC:.0%} d'accuracy CommonLingua.")
else:
    print(f"\n=== Diagnostic : {len(_langues_en_echec)} langue(s) sous "
          f"{SEUIL_ACCURACY_DIAGNOSTIC:.0%} d'accuracy CommonLingua ===")

# CORRECTIF (2026-10-29, revue -- probleme #1) : alimente la liste des
# langues empiriquement non fiables utilisee en production
# (detecter_langue_heuristique, section 13) -- cette cellule s'execute
# AVANT toute evaluation reelle (section 17), la mise a jour est donc bien
# en place au moment des premiers appels.
LANGUES_NON_FIABLES_COMMONLINGUA.update(_langues_en_echec.index)
if not _langues_en_echec.empty:
    print(
        "[production] LANGUES_NON_FIABLES_COMMONLINGUA mis a jour -> "
        f"{sorted(LANGUES_NON_FIABLES_COMMONLINGUA)} (detecter_langue_heuristique "
        "forcera desormais le fallback LLM pour ces langues, meme si un code "
        "CommonLingua est nominalement configure)."
    )

for _langue_echec, _accuracy in _langues_en_echec.items():
    _code_attendu = LANGUE_VERS_ISO_COMMONLINGUA.get(_langue_echec)
    _note_couverture = (
        f"code attendu '{_code_attendu}'" if _code_attendu
        else "AUCUN code CommonLingua -- langue non modelisee, echec structurel attendu"
    )
    _lignes_echec = df_comparaison_detecteurs[
        (df_comparaison_detecteurs[COLONNE_LANGUE] == _langue_echec)
        & (~df_comparaison_detecteurs["commonlingua_correct"])
    ]
    print(f"\n{_langue_echec} : accuracy={_accuracy:.0%}, "
          f"{len(_lignes_echec)} claims mal classes ({_note_couverture})")
    for _claim_echec in _lignes_echec["claim"].head(N_EXEMPLES_DIAGNOSTIC):
        _top3 = _predire_commonlingua(
            _modele_commonlingua, [_claim_echec], _idx2lang_commonlingua,
            _max_len_commonlingua, _device_commonlingua, top_k=3,
        )[0]
        print(f"  claim : {_claim_echec[:70]!r}")
        print(f"  top-3 : {_top3}")


# In[49]:


_df_plot_detect = resume_comparaison_detecteurs.drop(index="GLOBAL", errors="ignore")
fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(_df_plot_detect)), 4.3))
x = np.arange(len(_df_plot_detect)); w = 0.35
ax.bar(x - w / 2, _df_plot_detect["accuracy_langid"], width=w, label="langid", color=_PALETTE_RESULTATS[3])
ax.bar(x + w / 2, _df_plot_detect["accuracy_commonlingua"], width=w, label="CommonLingua", color=_PALETTE_RESULTATS[0])
ax.axhline(SEUIL_ACCURACY_DIAGNOSTIC, color="#767676", linestyle="--", linewidth=1,
           label=f"seuil diagnostic {SEUIL_ACCURACY_DIAGNOSTIC:.0%}")
ax.set_xticks(x); ax.set_xticklabels(_df_plot_detect.index, rotation=30, ha="right")
ax.set_ylim(0, 1.05); ax.legend(frameon=False)
ax.set_title("Comparaison langid vs CommonLingua, par langue")
plt.tight_layout(); plt.show()


# ## 13 quater. Shared prompts (agent with tools + forced verdict)

# In[50]:


# Regles de jugement communes aux DEUX chemins qui peuvent produire un
# verdict : l'agent avec outils (noeud_preparer_agent / noeud_agent_verification)
# ET le verdict force quand la limite de recherches est atteinte
# (noeud_finaliser). Extraites une seule fois ici pour eviter la duplication
# et garantir que les deux chemins jugent avec exactement les memes criteres.
_PHRASE_LABEL = (
    "Si un passage mentionne un 'Label connu pour CE claim proche', traite-le comme un simple indice, "
    "JAMAIS comme la reponse finale : un claim presque identique a l'affirmation utilisateur peut avoir un "
    "verdict oppose a cause d'une negation ou d'une nuance (dose, delai, contexte). Verifie toujours ta "
    "conclusion contre le texte de l'EVIDENCE associee, pas contre le label seul. "
    if AFFICHER_LABEL_KB else
    "Verifie toujours ta conclusion contre le texte de l'EVIDENCE associee. "
)
PROMPT_REGLES_VERDICT = (
    "REGLE STRICTE : base ton verdict UNIQUEMENT sur les preuves fournies, "
    "jamais sur tes connaissances internes. Si les preuves ne permettent pas "
    "de trancher, reponds Not_Enough_Information plutot que de deviner. "
    "" + _PHRASE_LABEL + "Compare explicitement l'affirmation (claim) a "
    "chaque preuve retenue, et verifie si les preuves se contredisent entre "
    "elles. INTERDICTION ABSOLUE : ne cite et ne reformule JAMAIS le CLAIM "
    "utilisateur ou le 'CLAIM proche trouve dans la base' comme s'il "
    "s'agissait d'une preuve -- seul le champ EVIDENCE constitue une preuve "
    "valide. Si un document retourne n'a aucune EVIDENCE non vide, ignore-le "
    "et ne t'en sers pas pour justifier le verdict.\n"
    "CALIBRATION DE LA CONFIANCE : la confiance mesure la solidite du "
    "verdict au vu des preuves, PAS la similarite textuelle claim/evidence. "
    "Utilise ce bareme : 0.90-1.00 preuve directe et complete ; 0.75-0.89 "
    "preuve forte avec une nuance mineure de formulation ; 0.50-0.74 preuve "
    "partielle ou ambigue ; 0.25-0.49 preuve faible ou indirecte ; 0.00-0.24 "
    "aucune preuve exploitable.\n"
    "QUALIFICATEURS FORTS : verifie explicitement les qualificatifs factuels "
    "forts ('seul', 'seule', 'toujours', 'jamais', 'tous', 'aucun'), ainsi "
    "que les doses, durees, populations, conditions et relations causales "
    "precises. Une preuve qui confirme seulement l'idee generale ne suffit "
    "PAS a confirmer une affirmation plus forte ou plus specifique -- si "
    "l'EVIDENCE soutient une version plus faible ou plus restreinte que le "
    "claim (ex: 'aide a reduire les symptomes' ne prouve pas 'est le seul "
    "remede'), le verdict doit refleter cet ecart, pas ignorer la nuance."
)

PROMPT_AGENT_VERIFICATION = (
    "Tu es un agent de verification de faits de sante. Utilise l'outil "
    "rechercher_connaissances autant de fois que necessaire pour rassembler "
    "des preuves. Si le contexte retourne par l'outil contient la mention "
    "[NOTE CONFIANCE FAIBLE], REFORMULE ta requete (synonymes, formulation "
    "plus generale ou plus specifique) avant de rappeler l'outil, plutot que "
    "de conclure sur des preuves fragiles.\n\n"
    + PROMPT_REGLES_VERDICT +
    "\n\nUne fois les preuves rassemblees, rends ton verdict final "
    "UNIQUEMENT en JSON strict, sans appel d'outil, SANS balises markdown "
    "(pas de ```json ni de ```), sans aucun texte avant ou apres. "
    # CORRECTIF (2026-10-20, demande explicite de l'auteur) : consigne ajoutee
    # en reponse directe au diagnostic ci-dessus (section 4 bis -- voir
    # _reparer_echappements_invalides) -- reduit la frequence du probleme A LA
    # SOURCE, en complement (pas a la place) du correctif de parsing, qui reste
    # le filet de securite si le modele ne respecte pas cette consigne.
    "N'echappe JAMAIS une apostrophe avec un backslash dans ta reponse JSON : "
    "ecris toujours ' (comme dans \"l'evidence\"), jamais \\' -- \\' n'est PAS "
    "un echappement JSON valide et invaliderait ta reponse entiere. "
    "Rends ton verdict sous la "
    "forme exacte : "
    '{"verdict": "supports|refutes|Not_Enough_Information", '
    '"confiance": 0.0-1.0, '
    '"comparaison_claim_evidence": "une phrase expliquant precisement en '
    'quoi la preuve confirme, infirme, ou ne permet pas de trancher '
    "l'affirmation, en te basant UNIQUEMENT sur le champ EVIDENCE\", "
    '"preuves_contradictoires": true/false}'
)

# Utilise quand MAX_APPELS_OUTIL est atteint : demande un verdict a partir du
# contexte RAG deja consolide (voir noeud_execution_outils), jamais de
# l'historique complet des messages -- economise le system prompt + tous les
# tool_calls/ToolMessage accumules. Le schema est garanti par
# llm_verdict_structure (with_structured_output), pas par une simple
# consigne textuelle.
PROMPT_VERDICT_FORCE_TEMPLATE = (
    "Nombre maximal de recherches atteint : tu dois rendre un verdict "
    "MAINTENANT, sans appel d'outil supplementaire, en te basant uniquement "
    "sur le contexte RAG ci-dessous.\n\n"
    + PROMPT_REGLES_VERDICT +
    "\n\nAffirmation a verifier : {claim}\n\n"
    "Contexte RAG (preuves recuperees) :\n{contexte_rag}"
)

print("Prompts partages OK")


# ## 14. Graph nodes

# ### Internal retry for unprotected LLM calls (added 2026-10-20)
# 
# `noeud_finaliser` (further below) already has 2 retries + a safety net around its call to `llm_verdict_structure`. `noeud_orchestrateur` (`llm_langue_structure`) and `noeud_agent_verification` (`llm_avec_outils`), on the other hand, had **no** local protection at all: a transient error (rate limit, network error) propagated straight up to the global retry of `_evaluer_une_ligne` (section 17), which replays **the entire graph** -- including knowledge-base searches that had already succeeded -- to recover from a single transient error on ONE LLM call.
# 
# `_invoquer_avec_tentatives_internes` adds a lightweight retry directly around these two calls, on the same principle as `noeud_finaliser`: it reduces waste (needlessly redone searches) and the number of log lines, but does NOT change the judgment produced by the model nor the global retry logic, which remains the final safety net if these retries also fail. **Does not reduce the frequency of the transient errors themselves** (server-side randomness, outside the client code's control) -- only the cost of recovering from them.

# In[51]:


def _invoquer_avec_tentatives_internes(fonction_invoke, nom_appel: str, max_tentatives: int = 2):
    """Tentative interne legere pour un appel LLM qui n'a pas deja sa propre
    protection (contrairement a noeud_finaliser, section 14 bis, qui a 2 tentatives
    + un filet de secours). Reconnait les memes erreurs transitoires que le retry
    global de _evaluer_une_ligne (section 17) -- rate-limit/quota (429) et le bug
    documente tool_use_failed/Tool call validation failed sur gpt-oss-120b/20b (voir
    langchain-ai/langchain#34155) -- et retente UNE fois avec un court delai avant de
    laisser l'erreur remonter (le retry global reste le filet de securite final, avec
    son propre backoff plus long). Toute autre erreur (non reconnue comme transitoire)
    remonte immediatement, sans attente inutile -- jamais de retry sur une erreur de
    contenu/logique.

    CORRECTIF (2026-11-04, carte bancaire acceptee, retour a OpenRouter/gpt-oss-120b) :
    le branchement tool_use_failed, retire temporairement pendant l'episode Gemini
    (sans equivalent documente sur ce fournisseur), est restaure -- redevenu pertinent
    puisque OpenRouter sert le MEME modele (gpt-oss-120b), potentiellement sujet au
    meme bug selon l'hebergeur vers lequel il route."""
    for tentative in range(max_tentatives):
        try:
            return fonction_invoke()
        except Exception as erreur:
            message = str(erreur)
            est_transitoire = any(s in message for s in (
                "rate_limit_exceeded", "429", "ResourceExhausted", "RESOURCE_EXHAUSTED", "quota",
                "tool_use_failed", "Tool call validation failed",
            ))
            if not est_transitoire or tentative == max_tentatives - 1:
                raise
            attente = 2 ** tentative * 2  # 2s puis 4s : court -- le retry global (section 17) gere le reste
            print(f"  [tentative interne] {nom_appel} : erreur transitoire "
                  f"({message[:80]}...), retry dans {attente:.0f}s...")
            time.sleep(attente)


print("_invoquer_avec_tentatives_internes OK (protege noeud_orchestrateur et noeud_agent_verification).")


# In[52]:


def noeud_orchestrateur(state: GraphState) -> GraphState:
    resultat_heuristique = detecter_langue_heuristique(state["message"])

    if resultat_heuristique is not None:
        langue, est_multilingue = resultat_heuristique
    else:
        prompt = f"""Detecte la langue principale du message suivant parmi EXACTEMENT
cette liste (n'en invente pas d'autre) : {LANGUES_CORPUS}.
Indique aussi s'il y a du melange de langues (code-switching : plusieurs
langues melangees dans une meme phrase).

Message: {state['message']}"""
        reponse = _invoquer_avec_tentatives_internes(
            lambda: llm_langue_structure.invoke([HumanMessage(content=prompt)]), "noeud_orchestrateur"
        )
        langue = reponse.langue if reponse.langue in LANGUES_CORPUS else LANGUE_PIVOT
        est_multilingue = reponse.est_multilingue

    state["langue_source"] = langue
    state["est_multilingue"] = est_multilingue
    return state


def route_orchestrateur(state: GraphState) -> str:
    if state["est_multilingue"]:
        return "code_switching_detecte"
    return "langue_unique_detectee"

print("noeud_orchestrateur / route_orchestrateur OK (nb_appels_outil deja defaulte via .get(...,0) ailleurs, plus besoin de l'initialiser ici)")


# In[53]:


def noeud_traduction(state: GraphState) -> GraphState:
    prompt = f"""Le message suivant melange plusieurs langues (code-switching),
dont {state['langue_source']}.

Tache (dans cet ordre) :
1. Traduis-le ENTIEREMENT en {LANGUE_PIVOT}, sans laisser un seul mot dans une
   autre langue.
2. Extrais-en uniquement l'affirmation de sante (le "claim"), de facon claire
   et concise, sans commentaire ni ajout.

Reponds uniquement avec le claim traduit en {LANGUE_PIVOT}, rien d'autre.

Message ({state['langue_source']}, code-switching) : {state['message']}"""
    reponse = llm.invoke([HumanMessage(content=prompt)])
    state["claim"] = _extraire_texte_llm(reponse.content).strip()
    state["langue_recherche"] = LANGUE_PIVOT
    return state

print("noeud_traduction OK")


# In[54]:


def noeud_preparer_agent(state: GraphState) -> GraphState:
    langue_recherche = state.get("langue_recherche") or state["langue_source"]
    claim = state.get("claim") or state["message"]
    state["langue_recherche"] = langue_recherche

    system = SystemMessage(content=PROMPT_AGENT_VERIFICATION)
    human = HumanMessage(content=f"Affirmation a verifier (langue: {langue_recherche}) : {claim}")
    state["messages"] = [system, human]
    return state

print("noeud_preparer_agent OK (prompt mutualise avec le verdict force, voir section 13 ter)")


# In[55]:


def noeud_agent_verification(state: GraphState) -> GraphState:
    reponse = _invoquer_avec_tentatives_internes(
        lambda: llm_avec_outils.invoke(state["messages"]), "noeud_agent_verification"
    )
    # nb_appels_outil n'est PLUS incremente ici : le comptage se fait
    # uniquement sur les recherches reellement executees, dans
    # noeud_execution_outils (voir correction ci-dessous).
    return {"messages": [reponse]}


def router_agent(state: GraphState) -> str:
    dernier_message = state["messages"][-1]
    veut_encore_chercher = bool(getattr(dernier_message, "tool_calls", None))
    limite_atteinte = state.get("nb_appels_outil", 0) >= MAX_APPELS_OUTIL

    if veut_encore_chercher and not limite_atteinte:
        return "preuves_insuffisantes"
    return "pret_pour_verdict"

print("noeud_agent_verification / router_agent OK (compteur corrige : "
      "incremente sur execution reelle, pas sur simple demande)")


# In[56]:


def _consolider_contexte_rag(documents_utilises: List[str], budget_tokens: int = BUDGET_TOKENS_CONTEXTE) -> str:
    """Fusionne les contextes RAG obtenus sur PLUSIEURS appels a l'outil (un
    appel initial + eventuelles reformulations, jusqu'a MAX_APPELS_OUTIL).

    Sans cette etape, le contexte grossirait a chaque reformulation (un
    contexte par appel, concatenes). Ici on reconstruit un contexte unique :
    - deduplique bloc par bloc (un meme passage retrouve deux fois par deux
      requetes differentes n'est garde qu'une fois) ;
    - borne par un budget de tokens GLOBAL (BUDGET_TOKENS_CONTEXTE), et non
      par appel -- la taille du contexte final ne depend donc plus du nombre
      de reformulations effectuees.
    """
    blocs_vus = set()
    blocs_retenus: List[str] = []
    tokens_utilises = 0

    for contexte in documents_utilises:
        for bloc in contexte.split("\n---\n"):
            bloc = bloc.strip()
            if not bloc or bloc in blocs_vus:
                continue
            nb_tokens_bloc = _compter_tokens(bloc)
            if tokens_utilises + nb_tokens_bloc > budget_tokens:
                continue
            blocs_vus.add(bloc)
            blocs_retenus.append(bloc)
            tokens_utilises += nb_tokens_bloc

    return "\n---\n".join(blocs_retenus) if blocs_retenus else "Aucun document trouve."


def noeud_execution_outils(state: GraphState) -> GraphState:
    """Remplace le ToolNode generique de langgraph.prebuilt.

    Differences volontaires :
    1. Le contexte retourne par CET appel est immediatement fusionne avec les
       appels precedents (voir _consolider_contexte_rag) et stocke dans
       state["documents_utilises"] / state["contexte_rag"] -- les preuves ne
       vivent plus seulement dans des ToolMessage epars.
    2. Le ToolMessage renvoye a l'agent contient ce contexte CONSOLIDE (deja
       deduplique et borne en tokens), pas le resultat brut de cet appel
       seul : la conversation envoyee au LLM ne grossit plus a chaque
       reformulation, elle reste plafonnee a BUDGET_TOKENS_CONTEXTE.
    """
    dernier_message = state["messages"][-1]
    documents_utilises = list(state.get("documents_utilises") or [])

    for tool_call in dernier_message.tool_calls:
        resultat_brut = rechercher_connaissances.invoke(tool_call["args"])
        documents_utilises.append(resultat_brut)

    contexte_rag = _consolider_contexte_rag(documents_utilises)

    tool_messages = [
        ToolMessage(content=contexte_rag, tool_call_id=tc["id"], name=tc["name"])
        for tc in dernier_message.tool_calls
    ]

    return {
        "messages": tool_messages,
        "documents_utilises": documents_utilises,
        "contexte_rag": contexte_rag,
        # Compteur incremente ICI (execution reelle), pas dans
        # noeud_agent_verification (simple demande) -- voir correction
        # du bug de comptage, cell precedente.
        "nb_appels_outil": state.get("nb_appels_outil", 0) + len(dernier_message.tool_calls),
    }

print("noeud_execution_outils OK (remplace ToolNode, contexte consolide et deduplique, compteur corrige)")


# In[57]:


def noeud_compacter_historique(state: GraphState) -> GraphState:
    """"Agent" de compaction de l'historique -- reduit l'epuisement du quota de tokens
    (journalier/RPD) pendant l'evaluation en masse (demande explicite, section 17).

    Constat : state["messages"] recoit un NOUVEAU ToolMessage a chaque aller-retour
    outils<->agent_verification (jusqu'a MAX_APPELS_OUTIL=2 reformulations). Mais
    noeud_execution_outils (cellule precedente) remplace DEJA le contenu de CHAQUE
    ToolMessage par le contexte consolide/deduplique sur TOUS les appels effectues
    jusqu'ici (_consolider_contexte_rag) : le ToolMessage le plus RECENT est donc, par
    construction, un sur-ensemble deduplique de tous les ToolMessages precedents. Renvoyer
    ces anciens ToolMessages en entier au LLM a l'appel suivant ne fait donc que payer deux
    fois les memes tokens de contexte (observe concretement sur le 3e appel LLM d'un claim
    ayant demande 2 reformulations : le prompt contenait alors a la fois l'ancien contexte
    ET sa version consolidee le contenant deja).

    Volontairement PAS un resume redige par un LLM (bien que ce soit la formulation
    initiale de la demande) : un resume regenere par un modele introduirait un risque de
    perte/deformation de l'EVIDENCE, alors que tout le pipeline est concu pour ne jamais
    laisser un LLM reformuler les preuves (cf. PROMPT_REGLES_VERDICT, section 13) -- et
    cela consommerait lui-meme des tokens supplementaires, contre-productif pour
    l'objectif vise. On se contente donc de remplacer deterministiquement le contenu des
    ToolMessages devenus strictement redondants par un marqueur court, SANS toucher au
    contexte consolide (contexte_rag) qui reste la seule source utilisee pour le verdict.

    Les id des messages sont preserves : le reducer add_messages (section 7) fait alors un
    remplacement en place (meme id = mise a jour), pas un ajout -- l'historique ne grossit
    jamais a cause de cette etape elle-meme.
    """
    messages = state["messages"]
    index_tool_messages = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(index_tool_messages) < 2:
        return state  # rien a compacter avant la 2e reformulation

    dernier_index = index_tool_messages[-1]
    PLACEHOLDER_COMPACTION = (
        "[resultat de recherche precedent -- deja fusionne et deduplique dans le contexte "
        "consolide du DERNIER resultat de recherche ci-dessous ; non repete ici pour "
        "limiter la consommation de tokens]"
    )
    messages_compactes = []
    a_change = False
    for i, m in enumerate(messages):
        if isinstance(m, ToolMessage) and i < dernier_index and m.content != PLACEHOLDER_COMPACTION:
            messages_compactes.append(
                ToolMessage(content=PLACEHOLDER_COMPACTION, tool_call_id=m.tool_call_id, name=m.name, id=m.id)
            )
            a_change = True
        else:
            messages_compactes.append(m)

    return {"messages": messages_compactes} if a_change else state

print("noeud_compacter_historique OK (nouveau noeud -- compacte les ToolMessages devenus "
      "redondants apres consolidation, economise des tokens sans toucher aux preuves)")


# In[58]:


def noeud_finaliser(state: GraphState) -> GraphState:
    dernier_message = state["messages"][-1]
    limite_atteinte = bool(getattr(dernier_message, "tool_calls", None))

    if limite_atteinte:
        # MAX_APPELS_OUTIL atteint et l'agent voulait encore chercher : on
        # force un verdict, mais UNIQUEMENT a partir de claim + contexte_rag
        # consolide (voir noeud_execution_outils) -- jamais de
        # state["messages"], qui contiendrait tout l'historique
        # system/human/AIMessage/ToolMessage accumule pendant la boucle.
        claim = state.get("claim") or state["message"]
        contexte_rag = state.get("contexte_rag") or "Aucun document trouve."
        prompt = PROMPT_VERDICT_FORCE_TEMPLATE.format(claim=claim, contexte_rag=contexte_rag)

        # llm_verdict_structure (method="json_schema") peut echouer de facon
        # intermittente (erreur transitoire d'infrastructure, pas liee au contenu
        # du prompt) -- voir le commentaire sur llm_verdict_json_fallback (section 12).
        # On retente une fois, puis on bascule sur le filet de secours en JSON natif
        # plutot que de laisser cette exception remonter et faire echouer toute la
        # ligne d'evaluation (_evaluer_une_ligne, section 17) pour un aleas
        # d'infrastructure evitable.
        try:
            verdict = llm_verdict_structure.invoke([HumanMessage(content=prompt)])
            data = verdict.model_dump()
        except Exception as erreur_structure:
            print(f"[avertissement] llm_verdict_structure a echoue "
                  f"({erreur_structure}) -- nouvelle tentative...")
            time.sleep(1.5)
            try:
                verdict = llm_verdict_structure.invoke([HumanMessage(content=prompt)])
                data = verdict.model_dump()
            except Exception as erreur_structure_2:
                print(f"[avertissement] Deuxieme echec de llm_verdict_structure "
                      f"({erreur_structure_2}) -- filet de secours JSON natif "
                      "(llm_verdict_json_fallback).")
                # CORRECTIF (2026-10-30, observe en production avec le fournisseur
                # precedent -- Groq/OpenAI-compatible, retire le 2026-11-04) :
                # llm_verdict_json_fallback est configure en mode JSON natif (section 12).
                # Certaines API exigent alors que le mot "json" apparaisse litteralement
                # dans le texte envoye, sinon elles renvoient une erreur 400 -- or
                # `prompt` (PROMPT_VERDICT_FORCE_TEMPLATE + PROMPT_REGLES_VERDICT) ne
                # contient jamais ce mot. On ajoute donc la consigne manquante UNIQUEMENT
                # pour cet appel (pas pour llm_verdict_structure, qui n'en a pas besoin :
                # sortie structuree via json_schema, pas un mode JSON brut) --
                # directement pertinent de nouveau sur OpenRouter/gpt-oss-120b (API
                # OpenAI-compatible), qui peut imposer cette meme exigence.
                prompt_secours = prompt + (
                    "\n\nReponds uniquement avec un objet JSON valide (format json), "
                    "sans aucun texte avant ou apres."
                )
                reponse_secours = llm_verdict_json_fallback.invoke([HumanMessage(content=prompt_secours)])
                data = _parser_verdict(reponse_secours.content)
    else:
        # Chemin normal : l'agent a lui-meme produit le JSON final (pas de
        # tool_calls sur son dernier message). Ce modele est lie aux outils
        # (llm_avec_outils) donc pas de with_structured_output ici -- on
        # parse le texte, avec une validation Pydantic defensive en cas de
        # sortie malformee (fallback plutot que crash).
        data = _parser_verdict(dernier_message.content)

    state["verdict"] = data.get("verdict", "Not_Enough_Information")
    # CORRECTIF (2026-10-21, voir VerdictOutput) : confiance peut desormais
    # etre None (champ omis par le modele, verdict quand meme conserve) --
    # float(None) leverait une TypeError, donc on ne convertit QUE si une
    # valeur a reellement ete fournie. None reste None (pas 0.0, qui serait
    # une fausse confiance "tres faible" inventee et biaiserait
    # calculer_calibration, section 17, qui l'exclut deja via dropna).
    confiance_brute = data.get("confiance")
    state["confiance"] = float(confiance_brute) if confiance_brute is not None else None
    state["comparaison_claim_evidence"] = data.get("comparaison_claim_evidence")
    state["preuves_contradictoires"] = data.get("preuves_contradictoires", False)

    if state["verdict"] == "erreur":
        # Echec technique de parsing (_parser_verdict, section 12) : on ne
        # doit JAMAIS demander au LLM de "restituer" ce non-verdict dans
        # noeud_explication (il n'en fait pas partie -- risque de verdict
        # invente). route_apres_finaliser (section 15) redirige directement
        # vers END pour ce cas ; on fixe ici un message explicite plutot que
        # de laisser "explication" vide.
        state["explication"] = (
            "Explication indisponible : echec technique lors de la generation "
            "du verdict (reponse du modele non exploitable). Aucun verdict "
            "fiable n'a pu etre etabli pour cette requete -- reessayez."
        )

    # Contexte deja consolide/deduplique par noeud_execution_outils : utilise
    # tel quel comme trace des preuves, plutot que reconstruit en re-scannant
    # les ToolMessage de state["messages"].
    contexte_rag = state.get("contexte_rag")
    state["documents_utilises"] = [contexte_rag] if contexte_rag else []
    return state

print("noeud_finaliser OK (verdict force base sur contexte_rag, jamais sur messages)")


# In[59]:


def _analyse_coherente(analyse: str) -> bool:
    """Garde-fou : le contexte RAG contient souvent PLUSIEURS documents
    retrouves (un par passage rerankee, ex. NB_DOCS_FINAUX=3), chacun avec
    son propre "Label connu". Un modele peut confondre "redige 3 rubriques"
    avec "redige un jugement par document" -- ce qui produit plusieurs
    verdicts contradictoires (un "supports" et un "refutes" dans la MEME
    explication) alors qu'un seul verdict (deja tranche en amont) doit etre
    explique. On verifie qu'il n'y a bien qu'UNE seule occurrence de chaque
    rubrique avant d'accepter la reponse."""
    # Ancrage en debut de ligne (^VERDICT: etc., re.MULTILINE) plutot qu'un
    # simple .count() sur toute la chaine : le prompt exige ces libelles en
    # tete de rubrique -- un .count() naif compterait aussi une mention du mot
    # "verdict" a l'interieur d'une phrase de justification et donnerait un
    # faux negatif (correction demandee en revue de code).
    return (
        len(re.findall(r"(?m)^VERDICT:", analyse)) == 1
        and len(re.findall(r"(?m)^JUSTIFICATION:", analyse)) == 1
        and len(re.findall(r"(?m)^SOURCE:", analyse)) == 1
    )


def _rediger_analyse(claim: str, verdict: str, confiance: Optional[float], docs_texte: str) -> str:
    """Agent 1 (redaction) : analyse TOUJOURS redigee en LANGUE_PIVOT (anglais).

    On isole volontairement cette etape de la traduction : le modele n'a ici
    qu'une seule tache (raisonner + rediger), dans la langue ou il est le plus
    fiable, quelle que soit la langue finale demandee par l'utilisateur.
    """
    # CORRECTIF (2026-10-21) : confiance peut desormais etre None (voir
    # VerdictOutput, section 4 bis -- champ omis par le modele sur un
    # verdict par ailleurs valide). f"{None:.0%}" leverait une TypeError ;
    # affichage textuel de repli ici, sans jamais inventer une valeur
    # numerique qui laisserait croire a une vraie confiance rapportee.
    confiance_affichage = f"{confiance:.0%}" if confiance is not None else "non rapportee par le modele"
    consigne_format = f"""Le VERDICT est DEJA TRANCHE (voir "Verdict technique" ci-dessus) --
ta seule tache est de le RESTITUER et de le JUSTIFIER, jamais de le
recalculer ni d'en proposer un autre. Le contexte ci-dessous peut contenir
PLUSIEURS documents preuve (plusieurs blocs "[score_faiss=...]"), chacun avec
son propre "Label connu" -- ce label concerne un AUTRE claim proche retrouve
dans la base, PAS l'affirmation analysee ici : ignore-le, il ne doit jamais
te faire changer ou dupliquer le verdict. Redige UNE SEULE FOIS chacune de
ces 3 rubriques (jamais une rubrique par document retrouve), entierement en
{LANGUE_PIVOT}, sans phrase d'introduction (le message original est deja
affiche separement), EXACTEMENT sous cette forme (avec ces libelles en
majuscules, une seule fois chacun) :
VERDICT: une phrase reprenant fidelement le verdict technique ci-dessus
(supports / refutes / Not_Enough_Information), sans le recalculer.
JUSTIFICATION: 3 phrases maximum, simple, sans jargon, STRICTEMENT
extractive/paraphrastique a partir du champ EVIDENCE -- n'ajoute aucune
consequence, interpretation medicale ou explication causale qui n'est pas
explicitement soutenue par le texte de l'EVIDENCE. Si la preuve ne permet pas
d'etablir une consequence, dis simplement qu'elle ne permet pas de
l'etablir, plutot que de la deduire toi-meme. Si plusieurs preuves
pertinentes existent, synthetise-les en UN raisonnement coherent, ne
juxtapose pas un raisonnement different par document.
SOURCE: indique le sujet du document d'ou vient la preuve principale (champ
"sujet_document" ci-dessus, ex: "Tetanus", "Ebola virus disease") suivi de
son identifiant (champ "id"). Si ces champs sont absents du contexte, ecris
"document interne de la base de connaissances, aucune metadonnee de source
disponible". Cite ensuite un extrait pertinent du champ EVIDENCE (entre
guillemets), JAMAIS le CLAIM ni l'affirmation utilisateur. Si aucune preuve
suffisante (EVIDENCE vide ou absente), ecris "no sufficient evidence"."""

    prompt = f"""Contexte (a NE JAMAIS recopier tel quel, sert uniquement a rediger) :
- Affirmation analysee : {claim}
- Verdict technique (deja tranche, a restituer sans le recalculer) : {verdict} (confiance : {confiance_affichage})
- Preuve (seule source autorisee, ne rien inventer au-dela) : {docs_texte}

{consigne_format}"""

    reponse = _extraire_texte_llm(llm.invoke([HumanMessage(content=prompt)]).content).strip()

    if not _analyse_coherente(reponse):
        # Retry unique avec rappel renforce, avant de tomber sur un fallback
        # deterministe garanti coherent (jamais de plantage silencieux, voir
        # meme philosophie que _parser_verdict / _traduire_plusieurs).
        prompt_correctif = prompt + (
            "\n\nATTENTION : ta reponse precedente contenait PLUSIEURS jugements "
            "distincts (un par document retrouve), ce qui est INTERDIT. Il n'y a "
            "qu'UN SEUL verdict a expliquer (celui donne ci-dessus), pas un par "
            "document. Corrige et ne produis chaque rubrique VERDICT:/"
            "JUSTIFICATION:/SOURCE: qu'UNE SEULE FOIS."
        )
        reponse = _extraire_texte_llm(
            llm.invoke([HumanMessage(content=prompt_correctif)]).content
        ).strip()

    if not _analyse_coherente(reponse):
        # Fallback deterministe (pas d'appel LLM) : moins riche mais garanti
        # coherent avec le verdict structure -- jamais de contradiction
        # affichee a l'utilisateur.
        return (
            f"VERDICT: {verdict}\n"
            f"JUSTIFICATION: unable to produce a reliable explanation for this "
            f"verdict (confidence: {confiance_affichage}) -- see raw evidence below.\n"
            f"SOURCE: {docs_texte[:300] if docs_texte else 'no sufficient evidence'}"
        )

    return reponse


def _traduire_plusieurs(textes: dict, langue_cible: str) -> dict:
    """Traduit plusieurs textes en UN SEUL batch NLLB-200 (remplace
    l'ancienne logique de marqueurs de bloc ===BLOC_N===, qui n'etait
    necessaire que pour un LLM generaliste instructable -- NLLB batch
    nativement plusieurs sequences dans un seul forward pass, sans avoir a
    lui demander de respecter un format de sortie)."""
    if langue_cible == LANGUE_PIVOT:
        return dict(textes)
    cles = list(textes.keys())
    traductions = _traduire_nllb([textes[cle] for cle in cles], langue_cible)
    return dict(zip(cles, traductions))


def _decouper_analyse_par_rubrique(analyse: str) -> Dict[str, str]:
    """Decoupe une analyse structuree (VERDICT:/JUSTIFICATION:/SOURCE:) en un
    dict {rubrique: contenu}. Suppose _analyse_coherente(analyse) == True
    (chaque rubrique apparait exactement une fois, en debut de ligne) --
    c'est deja garanti par _rediger_analyse avant l'appel a cette fonction.

    Ajoutee pour corriger un bug identifie en revue de code externe : avant
    ce correctif, noeud_explication traduisait le bloc ENTIER (labels inclus)
    via NLLB, ce qui produisait des labels traduits (ex: "VERDICT:" devenu
    "IRI:" en yoruba) au lieu de rester des marqueurs structurels fixes.
    """
    motifs = {
        "VERDICT": r"(?m)^VERDICT:\s*(.*?)(?=\n(?:JUSTIFICATION|SOURCE):|\Z)",
        "JUSTIFICATION": r"(?m)^JUSTIFICATION:\s*(.*?)(?=\n(?:VERDICT|SOURCE):|\Z)",
        "SOURCE": r"(?m)^SOURCE:\s*(.*?)(?=\n(?:VERDICT|JUSTIFICATION):|\Z)",
    }
    resultat: Dict[str, str] = {}
    for rubrique, motif in motifs.items():
        trouve = re.search(motif, analyse, re.DOTALL)
        resultat[rubrique] = trouve.group(1).strip() if trouve else ""
    return resultat


def _reassembler_analyse(contenus: Dict[str, str]) -> str:
    """Reconstruit le texte final a partir des 3 contenus deja traduits (ou
    non). Les labels VERDICT:/JUSTIFICATION:/SOURCE: restent TOUJOURS en
    {LANGUE_PIVOT} (non traduits) : ce sont des marqueurs structurels
    internes (utilises par ex. par _analyse_coherente et par tout code aval
    qui parserait l'explication), pas du contenu a localiser -- seul le
    texte APRES chaque label est traduit dans la langue cible.
    """
    return (
        f"VERDICT: {contenus['VERDICT']}\n"
        f"JUSTIFICATION: {contenus['JUSTIFICATION']}\n"
        f"SOURCE: {contenus['SOURCE']}"
    )


def noeud_explication(state: GraphState) -> GraphState:
    # Garde-fou local (pas de changement de graphe) : verdict="erreur" =
    # echec technique de parsing (_parser_verdict, section 12), pas un
    # verdict reel -- inutile et risque d'appeler le LLM pour "restituer" un
    # non-verdict qu'il ne connait pas (supports/refutes/Not_Enough_Information
    # seulement). Le message est deja fixe dans noeud_finaliser ; on sort tot,
    # sans toucher a la structure du graphe (edge "finaliser"->"explication"
    # reste simple et inconditionnel).
    if state.get("verdict") == "erreur":
        return state

    langue_cible = state.get("langue_cible") or state.get("langue_source") or LANGUE_PIVOT
    docs_texte = "\n---\n".join(state.get("documents_utilises") or [])
    claim = state.get("claim") or state["message"]

    analyse_pivot = _rediger_analyse(claim, state["verdict"], state["confiance"], docs_texte)

    if langue_cible == LANGUE_PIVOT:
        state["explication"] = analyse_pivot
        return state

    # CORRECTIF (bug labels traduits) : on ne traduit plus analyse_pivot en
    # un seul bloc (ce qui traduisait aussi "VERDICT:"/"JUSTIFICATION:"/
    # "SOURCE:"). On decoupe d'abord en 3 contenus separes, on ne traduit QUE
    # ces contenus (+ comparaison_claim_evidence, toujours en un seul appel
    # batch via _traduire_plusieurs), puis on reassemble avec des labels
    # fixes en LANGUE_PIVOT via _reassembler_analyse.
    contenus_pivot = _decouper_analyse_par_rubrique(analyse_pivot)

    comparaison_pivot = state.get("comparaison_claim_evidence")
    a_traduire = {
        "verdict_txt": contenus_pivot["VERDICT"],
        "justification_txt": contenus_pivot["JUSTIFICATION"],
        "source_txt": contenus_pivot["SOURCE"],
    }
    if comparaison_pivot:
        a_traduire["comparaison"] = comparaison_pivot

    traductions = _traduire_plusieurs(a_traduire, langue_cible)

    explication_finale = _reassembler_analyse({
        "VERDICT": traductions["verdict_txt"],
        "JUSTIFICATION": traductions["justification_txt"],
        "SOURCE": traductions["source_txt"],
    })
    if "comparaison" in traductions:
        state["comparaison_claim_evidence"] = traductions["comparaison"]

    # (L'ancienne verification post-traduction + retry avec prompt correctif
    # est retiree ici : elle etait necessaire uniquement contre un LLM
    # instructable pouvant "oublier" la consigne de langue -- NLLB-200 force
    # la langue de sortie via forced_bos_token_id, ce mode d'echec n'existe
    # plus. La qualite de traduction elle-meme reste a valider empiriquement
    # par langue sur le jeu d'evaluation, section 17.)

    state["explication"] = explication_finale
    return state

print("noeud_explication OK (labels VERDICT:/JUSTIFICATION:/SOURCE: fixes en LANGUE_PIVOT, "
      "seul le contenu de chaque rubrique + la comparaison sont traduits -- corrige le bug "
      "de labels traduits identifie en revue de code)")


# In[60]:


# TEST -- verifie _decouper_analyse_par_rubrique / _reassembler_analyse
# SANS appel LLM/API (logique pure de regex) : peut etre execute meme sans
# OPENROUTER_API_KEY ni acces reseau, avant de relancer un vrai appel au pipeline.
_exemple_analyse = (
    "VERDICT: The evidence supports this claim.\n"
    "JUSTIFICATION: WHO states that awareness is the main way to reduce "
    "exposure. This directly matches the claim.\n"
    "SOURCE: Crimean-Congo haemorrhagic fever (id=afrifact_data_health_650)"
)
_d = _decouper_analyse_par_rubrique(_exemple_analyse)
assert _analyse_coherente(_exemple_analyse), "l'exemple de test doit deja etre coherent"
assert set(_d.keys()) == {"VERDICT", "JUSTIFICATION", "SOURCE"}
assert _reassembler_analyse(_d) == _exemple_analyse, "round-trip casse -- regex a revoir"

# Cas avec retour a la ligne au milieu de JUSTIFICATION + mention du mot
# "verdict" dans le texte lui-meme (piege potentiel pour un .count() naif) :
_exemple_multiligne = (
    "VERDICT: refutes\n"
    "JUSTIFICATION: The verdict here relies on evidence, not opinion.\n"
    "This is a second line still part of justification.\n"
    "SOURCE: no sufficient evidence"
)
_d2 = _decouper_analyse_par_rubrique(_exemple_multiligne)
assert _reassembler_analyse(_d2) == _exemple_multiligne

print("TEST _decouper_analyse_par_rubrique / _reassembler_analyse : OK")


# ## 15. Full graph construction

# In[61]:


def construire_graphe(checkpointer=None, inclure_explication: bool = True):
    """checkpointer=None (par defaut) -> graphe SANS persistance d'etat.
    Passer un checkpointer (ex. MemorySaver()) pour activer la persistance
    (necessaire pour graph.get_state() / reprise de conversation sur un
    thread_id -- utilise pour la demo interactive, section 16).

    Depuis le correctif du 2026-10-08, un noeud "compacter_historique" s'intercale entre
    "outils" et "agent_verification" : il remplace les ToolMessages devenus redondants
    (deja fusionnes dans le contexte consolide le plus recent) par un marqueur court,
    pour limiter la consommation de tokens (quota journalier/RPD) en evaluation de masse -- voir
    noeud_compacter_historique ci-dessus pour le detail. N'affecte jamais le contexte
    (contexte_rag) utilise pour le verdict, uniquement l'historique renvoye au LLM.

    Pour l'evaluation en masse (section 17), on compile volontairement SANS
    checkpointer : MemorySaver() garde en RAM l'etat de CHAQUE thread_id et
    ne le libere jamais, or l'evaluation cree un thread_id unique par ligne
    -- sur le test set complet, la memoire grossirait indefiniment sans
    aucun benefice (pas de reprise de conversation necessaire en evaluation).

    inclure_explication=False (a utiliser en evaluation, voir graph_evaluation
    ci-dessous) court-circuite "finaliser" directement vers END, SANS passer
    par "explication" : ce noeud fait un appel LLM supplementaire
    (_rediger_analyse, jusqu'a max_tokens=2048) PUIS jusqu'a 3 appels de
    traduction NLLB, pour produire un texte narratif que rapport_metriques /
    calculer_calibration (section 17) n'utilisent JAMAIS -- elles ne lisent
    que state["verdict"] et state["confiance"]. Sur un test set de plusieurs
    centaines de lignes, ce noeud a lui seul peut representer une part
    importante du quota (tokens par jour, RPD) consomme pour rien en
    evaluation de masse. La demo interactive (section 16, graph avec
    checkpointer) garde inclure_explication=True : elle en a besoin.
    """
    graph = StateGraph(GraphState, input_schema=InputState, output_schema=OutputState)

    graph.add_node("orchestrateur", noeud_orchestrateur)
    graph.add_node("traduction", noeud_traduction)
    graph.add_node("preparer_agent", noeud_preparer_agent)
    graph.add_node("agent_verification", noeud_agent_verification)
    graph.add_node("outils", noeud_execution_outils)
    graph.add_node("compacter_historique", noeud_compacter_historique)
    graph.add_node("finaliser", noeud_finaliser)
    if inclure_explication:
        graph.add_node("explication", noeud_explication)

    graph.add_edge(START, "orchestrateur")

    graph.add_conditional_edges(
        "orchestrateur",
        route_orchestrateur,
        {
            "code_switching_detecte": "traduction",
            "langue_unique_detectee": "preparer_agent",
        },
    )

    graph.add_edge("traduction", "preparer_agent")
    graph.add_edge("preparer_agent", "agent_verification")

    graph.add_conditional_edges(
        "agent_verification",
        router_agent,
        {
            "preuves_insuffisantes": "outils",
            "pret_pour_verdict": "finaliser",
        },
    )
    graph.add_edge("outils", "compacter_historique")
    graph.add_edge("compacter_historique", "agent_verification")

    if inclure_explication:
        graph.add_edge("finaliser", "explication")
        graph.add_edge("explication", END)
    else:
        graph.add_edge("finaliser", END)

    if checkpointer is None:
        return graph.compile()
    return graph.compile(checkpointer=checkpointer)


# CORRECTIF (2026-10-08) : le message affiche annoncait "avec MemorySaver" mais la ligne
# l'activant etait commentee -- le graphe de demo etait en realite compile SANS persistance
# (graph.get_state()/reprise de conversation par thread_id, section 16, n'auraient pas
# fonctionne). On active reellement MemorySaver() pour que le code corresponde au message.
graph = construire_graphe(checkpointer=MemorySaver())
print("Graphe compile (avec MemorySaver, pour la demo interactive section 16)")


# In[62]:


# TEST -- affiche le schema du graphe. draw_mermaid_png() appelle l'API distante
# mermaid.ink : indisponible sans reseau. On ajoute un rendu hors-ligne (aucun
# reseau requis), qui repond aussi a la question "quels graphes peut-on afficher
# sans dependance externe ?" -- utile en soutenance si le reseau n'est pas garanti.

def _dessiner_graphe_offline(graphe_compile, chemin_sortie=None):
    """Rendu hors-ligne du graphe LangGraph : layout par niveaux (BFS depuis START,
    plus court chemin -- robuste aux cycles agent_verification<->outils)."""
    import matplotlib.pyplot as plt

    g = graphe_compile.get_graph()
    edges = list(g.edges)
    adjacence = {}
    for e in edges:
        adjacence.setdefault(e.source, []).append(e.target)

    niveaux = {"__start__": 0}
    file_attente = ["__start__"]
    while file_attente:
        courant = file_attente.pop(0)
        for suivant in adjacence.get(courant, []):
            if suivant not in niveaux:
                niveaux[suivant] = niveaux[courant] + 1
                file_attente.append(suivant)
    profondeur_max = max(niveaux.values(), default=0)
    for n in g.nodes:
        niveaux.setdefault(n, profondeur_max + 1)
        profondeur_max = max(profondeur_max, niveaux[n])

    par_niveau = {}
    for n, prof in niveaux.items():
        par_niveau.setdefault(prof, []).append(n)

    positions = {}
    for prof, noms in par_niveau.items():
        noms = sorted(noms)
        for i, nom in enumerate(noms):
            positions[nom] = (i - (len(noms) - 1) / 2, -prof)

    fig, ax = plt.subplots(figsize=(9, 1.5 * (profondeur_max + 1)))
    for e in edges:
        x1, y1 = positions[e.source]; x2, y2 = positions[e.target]
        couleur = "#E69F00" if e.conditional else "#333333"
        ax.annotate("", xy=(x2, y2 + 0.16), xytext=(x1, y1 - 0.16),
                    arrowprops=dict(arrowstyle="-|>", color=couleur, lw=1.3,
                                     connectionstyle="arc3,rad=0.15"))
    for nom, (x, y) in positions.items():
        ax.text(x, y, nom, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="#EAF3FA", ec="#0072B2", lw=1.4), zorder=3)
    xs = [p[0] for p in positions.values()]; ys = [p[1] for p in positions.values()]
    ax.set_xlim(min(xs) - 1, max(xs) + 1); ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.set_axis_off()
    plt.tight_layout()
    if chemin_sortie:
        plt.savefig(chemin_sortie, dpi=160)
    plt.show()


try:
    from IPython.display import Image, display
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception as e:
    print("Rendu Mermaid en ligne indisponible (pas d'acces reseau a mermaid.ink) :", e)
    print("Rendu hors-ligne alternatif (aucun reseau requis) :")
    _dessiner_graphe_offline(graph)
    print("\nSource Mermaid (texte, copiable dans un editeur Mermaid en ligne, ex. mermaid.live) :")
    print(graph.get_graph().draw_mermaid())


# In[63]:


# Graphe DEDIE A L'EVALUATION, sans checkpointer -- voir la
# docstring de construire_graphe ci-dessus. Chaque ligne evaluee est
# independante, la persistance d'etat par thread_id ne sert a rien
# ici et ferait grossir la RAM sans limite sur un gros test set.
#
# inclure_explication=False : le noeud "explication" (redaction LLM +
# traduction NLLB) est inutile pour l'evaluation (section 17 ne lit que
# verdict/confiance) et consomme une part significative du quota
# (tokens par jour, RPD) sur un test set complet -- le desactiver ici
# reduit sensiblement la consommation de tokens par run d'evaluation.
graph_evaluation = construire_graphe(checkpointer=None, inclure_explication=False)
print("Graphe d'evaluation compile (sans checkpointer, sans noeud explication -- economie de quota)")


# ## 16. Full pipeline execution

# In[64]:


# Interrupteur (2026-10-26, demande explicite de l'auteur : eviter tout gaspillage de
# tokens) : cette demonstration manuelle (UN seul claim) est desactivee par defaut --
# sans interrupteur, elle s'executait a CHAQUE "Run All", meme pendant un simple debogage
# d'une cellule plus haut, consommant des tokens pour rien. Mettre a True pour la
# relancer volontairement (ex. demo live pendant la soutenance).
EXECUTER_DEMO_MANUELLE = False

if EXECUTER_DEMO_MANUELLE:
    resultat = graph.invoke(
        {
            "message": "The alternative way due to the absence of vaccine is to raise awareness and educating people about the infection in order to exposure to the virus.",
            "langue_cible": "wolof",
        },
        config={"configurable": {"thread_id": "demo-notebook-1"}},
    )

    print("Verdict :", resultat["verdict"])
    print("Confiance :", resultat["confiance"])
    print("Comparaison claim/preuve :", resultat["comparaison_claim_evidence"])
    print("Preuves contradictoires :", resultat["preuves_contradictoires"])
    print("Explication :")
    print(resultat["explication"])
else:
    print("Démonstration manuelle SAUTÉE (EXECUTER_DEMO_MANUELLE=False) -- aucun appel LLM "
          "ici. Mettre EXECUTER_DEMO_MANUELLE = True puis relancer cette cellule pour la voir.")


# ## 5. Evaluation engine (test)

# In[65]:


import concurrent.futures  # BUG PRE-EXISTANT corrige : utilise plus bas (ThreadPoolExecutor,
                            # evaluer_sur_langue) mais jamais importe -- NameError silencieux
                            # tant que la cellule d'evaluation complete (section 17, plus bas)
                            # n'avait pas encore ete executee.
import threading
import time

from sklearn.metrics import classification_report, confusion_matrix


def normaliser_label(label) -> str:
    return str(label).strip().lower().replace(" ", "_")


def _charger_checkpoint_deduplique(chemin_sauvegarde: str) -> pd.DataFrame:
    """Charge le CSV de sauvegarde incrementale en dedupliquant par
    thread_id (garde la DERNIERE occurrence).

    Necessaire depuis que les lignes en "erreur" (pas seulement
    "erreur_quota") sont elles aussi retentees a la reprise (voir
    deja_traites plus bas, qui exclut les deux) : le fichier etant ecrit en
    mode append, une reprise laisse alors DEUX lignes pour le meme
    thread_id (l'ancien echec + le nouveau resultat). Sans deduplication,
    rapport_metriques et calculer_calibration compteraient ce claim deux
    fois et biaiseraient le taux d'echec technique ET les metriques de
    classification. Reecrit le fichier dedupliquer sur disque quand des
    doublons sont trouves, pour que le fichier reste propre au fil des
    reprises successives plutot que de grossir indefiniment."""
    df = pd.read_csv(chemin_sauvegarde)
    n_avant = len(df)
    df = df.drop_duplicates(subset="thread_id", keep="last").reset_index(drop=True)
    if len(df) < n_avant:
        print(f"  [nettoyage] {n_avant - len(df)} doublon(s) de thread_id retire(s) "
              f"(reprises precedentes) dans {chemin_sauvegarde}.")
        df.to_csv(chemin_sauvegarde, index=False)
    return df


# ---- Gestion du rate-limit / quota de l'API (CORRECTIF 2026-11-04, demande explicite --
# carte bancaire acceptee, Groq et Gemini retires, notebook desormais OpenRouter
# UNIQUEMENT) ----
#
# Version avec hebergement direct Groq : le message d'erreur 429 de Groq indiquait un
# delai d'attente exact ("Please try again in 23m45.123s"), parse pour distinguer un
# rate-limit court terme (RPM/TPM) d'un quota journalier epuise (TPD). OpenRouter (proxy
# vers divers hebergeurs du meme modele) ne garantit pas ce format de message -- la
# distinction precise est donc abandonnee au profit d'un mecanisme plus simple et prudent :
# backoff exponentiel classique a chaque tentative, puis, si le rate-limit persiste malgre
# TOUTES les tentatives d'une ligne (signe plus probable d'un quota epuise que d'un simple
# pic transitoire), pause globale fixe pour TOUTES les lignes en attente.
_verrou_quota = threading.Lock()
_quota_journalier_reinitialise_a: Optional[float] = None  # epoch (time.time()), partage entre threads
_DUREE_PAUSE_QUOTA_PROBABLE_S = 300.0  # 5 min -- duree fixe de securite, pas une estimation precise


def _evaluer_une_ligne(
    langue: str, claim: str, label_vrai: str, thread_id: str, max_tentatives: int = 4
) -> dict:
    """Evalue UNE ligne. Fonction isolee (plutot qu'inline dans la boucle)
    pour pouvoir etre soumise a un ThreadPoolExecutor.

    Retry avec backoff sur les erreurs de rate-limit/quota -- auparavant ce retry
    n'existait que dans la variante de comparaison de modeles (commentee en fin de
    notebook) ; le chemin d'evaluation principal echouait immediatement sur un 429,
    faussant les metriques finales du memoire par des lignes "erreur" evitables. Les
    erreurs NON liees au rate-limit echouent immediatement (pas de retry inutile) --
    SAUF le bug documente tool_use_failed/Tool call validation failed sur gpt-oss-120b/20b
    (voir langchain-ai/langchain#34155), traite a part (retry court, SANS impact sur le
    quota global) car sans lien avec un epuisement de quota.

    Si le rate-limit persiste malgre TOUTES les tentatives de cette ligne, on marque le
    quota comme possiblement epuise globalement (_quota_journalier_reinitialise_a,
    partage entre threads via _verrou_quota) pour une duree fixe de securite
    (_DUREE_PAUSE_QUOTA_PROBABLE_S), afin que TOUTES les lignes en attente s'arretent
    immediatement au lieu de continuer a interroger l'API en vain, et on retourne
    "erreur_quota" (distinct de "erreur") pour que ces lignes soient identifiables et
    re-evaluables lors d'une reprise (voir chemin_sauvegarde plus bas)."""
    global _quota_journalier_reinitialise_a

    verdict_predit, confiance = "erreur", None
    for tentative in range(max_tentatives):
        with _verrou_quota:
            attente_globale = _quota_journalier_reinitialise_a
        if attente_globale is not None and time.time() < attente_globale:
            # Quota deja detecte comme possiblement epuise par un AUTRE thread pendant que
            # celui-ci attendait son tour : inutile d'appeler l'API pour se le faire redire.
            verdict_predit = "erreur_quota"
            break
        try:
            resultat = graph_evaluation.invoke(
                {"message": claim, "langue_cible": langue},
                config={"configurable": {"thread_id": thread_id}},
            )
            verdict_predit = normaliser_label(resultat.get("verdict", "not_enough_information"))
            confiance = resultat.get("confiance")
            break
        except Exception as e:
            message = str(e)
            est_erreur_transitoire_outil = (
                "tool_use_failed" in message or "Tool call validation failed" in message
            )
            est_rate_limit = any(s in message for s in (
                "rate_limit_exceeded", "429", "ResourceExhausted", "RESOURCE_EXHAUSTED", "quota",
            ))
            if not est_rate_limit and not est_erreur_transitoire_outil:
                print(f"Erreur sur {thread_id} :", e)
                break

            if est_erreur_transitoire_outil:
                # Bug documente gpt-oss-120b/20b (tool_use_failed), SANS lien avec un
                # epuisement de quota -- retry court dedie, jamais la pause globale.
                if tentative < max_tentatives - 1:
                    attente = 2 ** tentative * 3
                    print(f"  Erreur transitoire (tool_use_failed) sur {thread_id}, "
                          f"retry dans {attente:.0f}s...")
                    time.sleep(attente)
                    continue
                print(f"Erreur sur {thread_id} :", e)
                break

            if tentative < max_tentatives - 1:
                attente = 2 ** tentative * 5  # backoff exponentiel classique (5s/10s/20s/40s)
                print(f"  429/quota sur {thread_id}, retry dans {attente:.0f}s...")
                time.sleep(attente)
                continue

            # Derniere tentative epuisee sans succes : on suppose un quota (journalier/RPD)
            # probablement epuise plutot qu'un simple pic transitoire, et on met en pause
            # TOUTES les lignes pendant une duree fixe de securite.
            with _verrou_quota:
                _quota_journalier_reinitialise_a = time.time() + _DUREE_PAUSE_QUOTA_PROBABLE_S
            print(
                f"  Rate-limit persistant sur {thread_id} apres {max_tentatives} tentatives -- "
                f"quota probablement epuise, pause de {_DUREE_PAUSE_QUOTA_PROBABLE_S / 60:.0f} min "
                "pour toutes les lignes (voir chemin_sauvegarde pour reprendre sans perte)."
            )
            verdict_predit = "erreur_quota"
            break

    return {
        "langue": langue,
        "claim": claim,
        "label_vrai": label_vrai,
        "thread_id": thread_id,
        "verdict_predit": verdict_predit,
        "confiance": confiance,
    }


def evaluer_sur_langue(
    langue: str,
    df_eval: pd.DataFrame,
    n_echantillon: Optional[int] = None,
    n_workers: int = 4,
    chemin_sauvegarde: Optional[str] = None,
) -> pd.DataFrame:
    """n_workers controle le nombre de lignes traitees EN PARALLELE (via
    ThreadPoolExecutor). Les appels LLM sont I/O-bound : paralleliser reduit
    le temps total quasi lineairement jusqu'a ce qu'on touche le rate-limit
    de l'API -- si tu vois des erreurs 429 dans les logs, baisse n_workers.
    Les modeles d'embeddings/reranking (CPU ou GPU) sont partages entre
    threads : c'est le comportement standard de PyTorch en inference (pas
    de gradient, pas d'etat mutable partage) et ne pose pas de probleme de
    coherence, mais le gain de parallelisme sur CETTE partie precise reste
    borne par le nombre de coeurs CPU (ou par le GPU) disponibles.

    chemin_sauvegarde (optionnel) : chemin d'un CSV mis a jour ligne par
    ligne au fur et a mesure (append). Utile car un quota journalier/RPD
    peut interrompre un run avant la fin -- relancer avec le MEME
    chemin_sauvegarde saute automatiquement les lignes deja evaluees
    (identifiees par thread_id) et ne refait QUE le travail restant, au lieu
    de tout recommencer et de re-attendre le quota inutilement pour des
    lignes deja obtenues.
    """
    colonne_claim = f"{langue}_claim"
    if colonne_claim not in df_eval.columns:
        print(f"Colonne {colonne_claim} absente de {FICHIER_EVALUATION}, langue ignoree.")
        return pd.DataFrame()

    sous_ensemble = df_eval.dropna(subset=[colonne_claim, "class"])
    if n_echantillon:
        sous_ensemble = sous_ensemble.sample(n=min(n_echantillon, len(sous_ensemble)), random_state=42)

    deja_traites = set()
    if chemin_sauvegarde and os.path.exists(chemin_sauvegarde):
        _df_deja = _charger_checkpoint_deduplique(chemin_sauvegarde)
        # Ne saute que les lignes deja RESOLUES avec succes (ni "erreur", ni
        # "erreur_quota") : une ligne interrompue par le quota doit etre
        # retentee a la reprise, pas consideree comme faite.
        _resolues = _df_deja[~_df_deja["verdict_predit"].isin(["erreur", "erreur_quota"])]
        deja_traites = set(_resolues.loc[_resolues["langue"] == langue, "thread_id"].astype(str))
        if deja_traites:
            print(f"  {langue}: {len(deja_traites)} ligne(s) deja evaluee(s) avec succes "
                  f"(reprise depuis {chemin_sauvegarde}), non refaites.")

    taches = [
        (
            langue,
            ligne[colonne_claim],
            normaliser_label(ligne["class"]),
            f"eval-{langue}-{ligne.get('id', idx_ligne)}",
        )
        for idx_ligne, ligne in sous_ensemble.iterrows()
        if f"eval-{langue}-{ligne.get('id', idx_ligne)}" not in deja_traites
    ]

    lignes_resultats = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_evaluer_une_ligne, *tache) for tache in taches]
        for future in concurrent.futures.as_completed(futures):
            resultat = future.result()
            lignes_resultats.append(resultat)
            if chemin_sauvegarde:
                # Sauvegarde INCREMENTALE (une ligne a la fois, mode append) :
                # en cas d'interruption par le quota journalier, aucune
                # ligne deja obtenue n'est perdue -- une reprise ulterieure
                # (meme chemin_sauvegarde) ne refait que ce qui manque.
                pd.DataFrame([resultat]).to_csv(
                    chemin_sauvegarde, mode="a",
                    header=not os.path.exists(chemin_sauvegarde), index=False,
                )

    if chemin_sauvegarde and os.path.exists(chemin_sauvegarde):
        _df_total = _charger_checkpoint_deduplique(chemin_sauvegarde)
        return _df_total[_df_total["langue"] == langue].reset_index(drop=True)
    return pd.DataFrame(lignes_resultats)


def evaluer_pipeline(
    jeu: str = "test",
    n_echantillon_par_langue: Optional[int] = 20,
    n_workers: int = 2,
    chemin_sauvegarde: Optional[str] = None,
) -> pd.DataFrame:
    """Évalue le pipeline sur le jeu de TEST -- seul jeu d'évaluation du notebook depuis le
    26/10/2026 (demande explicite de l'auteur : plus de phase de développement/validation
    séparée ; train sert uniquement à construire la KB, test est la seule évaluation).
    Protégé : refusé tant que la configuration n'est pas gelée (CONFIG_GELEE=True, section 9)
    et refusé une 2e fois (fichier verrou)."""
    if jeu != "test":
        raise ValueError(f"jeu doit valoir 'test' (reçu : {jeu!r}) -- il n'y a plus de jeu de "
                          "validation séparé dans ce notebook (voir note en tête de notebook).")
    if not globals().get("CONFIG_GELEE", False):
        raise RuntimeError("Test refusé : configuration non gelée (exécuter la section 9 d'abord).")
    if os.path.exists(TEST_LOCK_FILE):
        raise RuntimeError("Test refusé : il a déjà été exécuté (verrou présent). "
                           "Relancer le test après avoir vu ses résultats invalide le protocole.")
    if n_echantillon_par_langue is not None:
        raise RuntimeError("Le test final s'évalue en entier : n_echantillon_par_langue doit valoir None.")
    _actif = _nom_modele_llm(globals().get("llm"))
    if _actif != MODEL:
        raise RuntimeError(f"Test refusé : LLM actif = '{_actif}' alors que la configuration prévoit '{MODEL}'. "
                           "Relancer la cellule de construction du LLM (section 12).")
    fichier = FICHIER_EVALUATION
    df_eval = pd.read_csv(fichier)
    resultats = pd.concat([
        evaluer_sur_langue(langue, df_eval, n_echantillon_par_langue, n_workers=n_workers,
                           chemin_sauvegarde=chemin_sauvegarde)
        for langue in LANGUES_CORPUS], ignore_index=True)
    resultats = ajouter_instance_id(resultats, df_eval)
    # Verrou posé seulement si le run est terminé sans échec technique excessif :
    # un run interrompu par le quota reste REPRENABLE (mêmes lignes sautées via chemin_sauvegarde).
    if jeu == "test" and taux_echec_technique(resultats) <= SEUIL_ECHEC_TECHNIQUE_MAX:
        open(TEST_LOCK_FILE, "w").write(datetime.datetime.now().isoformat())
    return resultats


def ajouter_instance_id(resultats: pd.DataFrame, df_source: pd.DataFrame) -> pd.DataFrame:
    """Ajoute instance_id (= document) à partir du thread_id 'eval-{langue}-{id}'.
    Sert d'unité de regroupement pour le bootstrap : les claims d'un même document
    (et leurs traductions) ne sont PAS des observations indépendantes."""
    correspondance = dict(zip(df_source["id"].astype(str), df_source["instance_id"].astype(str)))
    ids = resultats["thread_id"].astype(str).str.split("-", n=2).str[2]
    resultats = resultats.copy()
    resultats["instance_id"] = ids.map(correspondance)
    manquants = int(resultats["instance_id"].isna().sum())
    assert manquants == 0, f"{manquants} thread_id sans instance_id correspondant"
    return resultats


def _rapport_metriques_brut(resultats_eval: pd.DataFrame) -> None:
    if resultats_eval.empty:
        print("Aucun resultat a evaluer.")
        return

    # "erreur"/"erreur_quota" regroupent des echecs TECHNIQUES distincts d'un
    # vrai jugement du modele : echec d'invocation du graphe (rate-limit
    # court terme epuise malgre le retry -- "erreur"), quota journalier
    # epuise avant d'avoir pu evaluer la ligne (voir _evaluer_une_ligne --
    # "erreur_quota"), et JSON de verdict invalide (_parser_verdict, section
    # 12 -- "erreur"). Les compter comme Not_Enough_Information biaiserait
    # cette classe et melangerait fiabilite d'infrastructure et qualite de
    # jugement -- on les isole donc du calcul de classification_report/
    # confusion_matrix, mais on rapporte leur taux explicitement (silence =
    # les cacher).
    n_total = len(resultats_eval)
    erreurs = resultats_eval[resultats_eval["verdict_predit"].isin(["erreur", "erreur_quota"])]
    resultats_valides = resultats_eval[~resultats_eval["verdict_predit"].isin(["erreur", "erreur_quota"])]

    print(f"=== Taux d'echec technique : {len(erreurs)}/{n_total} ({len(erreurs) / n_total:.1%}) ===")
    if not erreurs.empty:
        print(erreurs.groupby(["langue", "verdict_predit"]).size().rename("nb").to_string())
    print()

    if resultats_valides.empty:
        print("Aucun resultat exploitable (100% d'echecs techniques) -- rien a rapporter.")
        return

    print(f"=== Rapport global (hors echecs techniques, n={len(resultats_valides)}) ===")
    print(classification_report(
        resultats_valides["label_vrai"], resultats_valides["verdict_predit"], zero_division=0
    ))

    print("=== Matrice de confusion (globale, hors echecs techniques) ===")
    labels = sorted(set(resultats_valides["label_vrai"]) | set(resultats_valides["verdict_predit"]))
    print(pd.DataFrame(
        confusion_matrix(resultats_valides["label_vrai"], resultats_valides["verdict_predit"], labels=labels),
        index=labels, columns=labels,
    ))

    print("\n=== Accuracy par langue (hors echecs techniques) ===")
    #
    # La note de limite structurelle etait ecrite en dur pour le twi (seule
    # langue concernee dans l'ancien perimetre a 6 langues). Elle est
    # desormais DEDUITE des tables de correspondance : toute langue du
    # corpus modelisee seulement par sa macrolangue, ou absente d'une table,
    # est signalee automatiquement. Avec un corpus detecte dans les CSV
    # (section 2), c'est le seul moyen de ne pas laisser passer en silence
    # le meme probleme sur l'oromo (gaz), le swahili (swh) ou l'akan.
    _macrolangues = {"twi": "akan", "oromo": "oromo occidental central", "swahili": "swahili cotier"}
    for langue, groupe in resultats_valides.groupby("langue"):
        exactitude = (groupe["label_vrai"] == groupe["verdict_predit"]).mean()
        print(f"  {langue}: {exactitude:.1%} (n={len(groupe)})")

        limites = []
        if langue in _macrolangues:
            limites.append(
                f"modelisee seulement via {_macrolangues[langue]} "
                "(CommonLingua section 13 / NLLB-200 section 13 ter), pas isolement"
            )
        if langue not in LANGUE_VERS_ISO_COMMONLINGUA:
            limites.append("non couverte par CommonLingua -- detection via fallback LLM uniquement")
        if langue not in LANGUE_VERS_FLORES:
            limites.append("absente de FLORES-200 -- explication finale rendue en anglais")
        if limites:
            print(f"    NB (limite structurelle du perimetre, pas seulement du pipeline) : "
                  f"{' ; '.join(limites)}. A rappeler explicitement dans le memoire.")

def calculer_calibration(resultats_eval: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Calibration de la confiance auto-rapportee par le LLM (point critique
    de la revue : le bareme de confiance donne dans PROMPT_REGLES_VERDICT est
    une INSTRUCTION textuelle, pas une garantie -- rien ne prouve a priori que
    "confiance=0.85" correspond a ~85% de bonnes reponses).

    Direction de la comparaison : `correct` compare label_vrai a
    verdict_predit apres normalisation identique (normaliser_label des deux
    cotes), coherent avec rapport_metriques ci-dessus.

    Retourne, par bin de confiance : le nombre d'exemples, la confiance
    moyenne dans le bin, et l'accuracy reelle observee dans ce bin.
    L'ecart moyen (pondere par bin) entre les deux colonnes est l'ECE
    (Expected Calibration Error) : plus il est proche de 0, mieux la
    confiance est calibree. A calculer sur resultats_eval APRES une
    evaluation reelle (section 17) -- vide/non pertinent sur des donnees
    simulees.
    """
    # Exclut aussi les echecs techniques ("erreur", confiance=0.0 factice --
    # voir _parser_verdict et rapport_metriques ci-dessus) : leur confiance
    # est un artefact du fallback, pas un jugement du modele, et les inclure
    # fausserait le bin de plus basse confiance.
    df = resultats_eval[~resultats_eval["verdict_predit"].isin(["erreur", "erreur_quota"])].dropna(subset=["confiance"]).copy()
    if df.empty:
        print("Aucune confiance exploitable (colonne vide ou 100% d'echecs techniques) -- rien a calibrer.")
        return pd.DataFrame()

    df["correct"] = df["label_vrai"] == df["verdict_predit"]
    df["bin"] = pd.cut(df["confiance"], bins=n_bins, include_lowest=True)

    calibration = df.groupby("bin", observed=True).agg(
        n=("correct", "size"),
        confiance_moyenne=("confiance", "mean"),
        accuracy_observee=("correct", "mean"),
    )
    calibration["ecart_abs"] = (calibration["confiance_moyenne"] - calibration["accuracy_observee"]).abs()
    ece = (calibration["ecart_abs"] * calibration["n"]).sum() / calibration["n"].sum()
    print(f"ECE (Expected Calibration Error) : {ece:.3f} (0 = parfaitement calibre)")
    return calibration


print("Fonctions d'evaluation OK (parallelisees par ligne via ThreadPoolExecutor, "
      "retry 429 inclus, calibration de la confiance disponible via calculer_calibration)")


# In[66]:


# --- Garde-fou : métriques NON déclarées si trop d'échecs techniques ---
def taux_echec_technique(resultats: pd.DataFrame) -> float:
    if resultats.empty: return 1.0
    return float(resultats["verdict_predit"].isin(["erreur", "erreur_quota"]).mean())

def rapport_metriques(resultats_eval: pd.DataFrame) -> None:
    taux = taux_echec_technique(resultats_eval)
    if taux > SEUIL_ECHEC_TECHNIQUE_MAX:
        print(f"MÉTRIQUES NON DÉCLARÉES : taux d'échec technique {taux:.1%} > seuil préenregistré "
              f"{SEUIL_ECHEC_TECHNIQUE_MAX:.0%}. Diagnostiquer puis relancer (les lignes en échec sont retentées).")
        return
    _df = resultats_eval[~resultats_eval["verdict_predit"].isin(["erreur", "erreur_quota"])]
    _maj = _df["label_vrai"].astype(str).str.lower().value_counts(normalize=True)
    _id = _df["thread_id"].astype(str).str.split("-", n=2).str[2]
    print(f"[Référence] baseline classe majoritaire = {_maj.iloc[0]:.1%} ({_maj.index[0]}) | NEI prédit = "
          f"{(_df['verdict_predit'].astype(str).str.lower() == 'not_enough_information').mean():.1%} | "
          f"{len(_df)} lignes = {_id.nunique()} claims distincts"
          + (f" = {_df['instance_id'].nunique()} documents" if "instance_id" in _df.columns else "")
          + " (les langues sont des traductions des mêmes claims : l'effectif indépendant est le nombre de claims, pas de lignes).")
    _rapport_metriques_brut(resultats_eval)

print("Garde-fou d'échec technique actif (seuil =", SEUIL_ECHEC_TECHNIQUE_MAX, ")")


# ### 5 bis. Additional metrics (retrieval, calibration, per-document uncertainty)

# In[67]:


from sklearn.isotonic import IsotonicRegression
from scipy.stats import chi2, binomtest


# ---- 1. Recall@k / precision@k du retrieval seul (sans appel LLM) ----
#
# CORRECTIF (P1 de l'audit, 2026-09-11, gravite CRITIQUE) : la version
# originale comparait le texte de l'evidence EXACTEMENT
# (evidence_attendue in evidences_candidats). Depuis la correction du
# split (section 3), KB et test sont DISJOINTS PAR CONSTRUCTION (0
# document et 0 evidence partages, verifie par assertion) -- donc AUCUNE
# evidence de test ne peut, par definition, se retrouver mot pour mot
# dans la KB. Le recall@k/precision@k a 0.0% pour toutes les langues
# du corpus n'etait donc pas un signal sur la qualite du retriever, mais une consequence
# mathematique garantie du split lui-meme.
#
# Nouvelle definition : succes = la similarite cosinus entre l'embedding
# de l'evidence RETROUVEE et l'embedding de l'evidence ATTENDUE depasse
# un seuil. Reutilise l'encodeur deja charge par le pipeline (_encoder,
# section 8/9 -- BAAI/bge-m3, embeddings normalises donc produit scalaire
# = cosinus, cf. normalize_embeddings=True section 8) -- aucune nouvelle
# dependance. Les noms de fonctions et de colonnes (hit_at_k_faiss,
# hit_at_k_rerank) sont conserves pour ne rien casser en aval
# (sections 17 ter/quater) -- seul le CRITERE de succes change.

def evaluer_retrieval(df_eval: pd.DataFrame, langue: str, k_candidats: int = NB_CANDIDATS_INITIAUX,
                       k_final: int = NB_DOCS_FINAUX, seuil_similarite: float = 0.75) -> pd.DataFrame:
    """Pour chaque claim de df_eval, mesure la similarite cosinus (embeddings bge-m3) entre
    l'evidence attendue et la meilleure evidence retrouvee parmi les k_candidats du FAISS
    (recall@k avant reranking) et parmi les k_final retenus apres reranking (precision@k_final).
    Aucun appel LLM. seuil_similarite=0.75 est un point de depart raisonnable, PAS une valeur
    validee -- voir _valider_seuil_similarite ci-dessous pour la calibrer sur un echantillon."""
    colonne_claim, colonne_evidence = f"{langue}_claim", f"{langue}_evidence"
    if colonne_claim not in df_eval.columns:
        return pd.DataFrame()

    lignes = []
    for _, ligne in df_eval.dropna(subset=[colonne_claim, colonne_evidence]).iterrows():
        requete = ligne[colonne_claim]
        evidence_attendue = str(ligne[colonne_evidence]).strip()
        embedding_attendu = _encoder([evidence_attendue], est_une_requete=False)[0]

        # CORRECTIF (2026-11-04, demande explicite -- limite "MRR/nDCG non calcules (rang non
        # stocke)", section 11) : en plus du MAX de similarite (deja utilise pour hit_at_k), on
        # retient desormais la POSITION (rang, 1-indexe) du candidat qui porte ce max, dans l'ordre
        # ou le retriever/reranker les a lui-meme classes. Cote "relevance" : un seul candidat est
        # juge pertinent par requete (celui le plus proche de l'evidence attendue, SI au-dessus du
        # seuil) -- meme convention que hit_at_k, juste complete par SA position. rang=None si la
        # liste de candidats est vide (aucun calcul de similarite possible).
        candidats = kb.rechercher(langue=langue, requete=requete, k=k_candidats)
        evidences_candidats = [str(c["metadata"].get("evidence", "")).strip() for c in candidats]
        if evidences_candidats:
            similarites = _encoder(evidences_candidats, est_une_requete=False) @ embedding_attendu
            _idx_meilleur = int(np.argmax(similarites))
            meilleure_similarite_candidats = float(similarites[_idx_meilleur])
            rang_candidats = _idx_meilleur + 1
        else:
            meilleure_similarite_candidats, rang_candidats = 0.0, None
        trouve_dans_candidats = meilleure_similarite_candidats >= seuil_similarite

        finaux = reranker_documents(requete, candidats, k=k_final)
        evidences_finales = [str(c["metadata"].get("evidence", "")).strip() for c in finaux]
        if evidences_finales:
            similarites_finales = _encoder(evidences_finales, est_une_requete=False) @ embedding_attendu
            _idx_meilleur_final = int(np.argmax(similarites_finales))
            meilleure_similarite_finale = float(similarites_finales[_idx_meilleur_final])
            rang_rerank = _idx_meilleur_final + 1
        else:
            meilleure_similarite_finale, rang_rerank = 0.0, None
        trouve_apres_rerank = meilleure_similarite_finale >= seuil_similarite

        lignes.append({"langue": langue, "id": ligne.get("id"),
                        "similarite_max_candidats": meilleure_similarite_candidats,
                        "similarite_max_rerank": meilleure_similarite_finale,
                        "hit_at_k_faiss": trouve_dans_candidats,
                        "hit_at_k_rerank": trouve_apres_rerank,
                        "rang_candidats": rang_candidats,
                        "rang_rerank": rang_rerank})
    return pd.DataFrame(lignes)


def rapport_retrieval(df_eval: pd.DataFrame, seuil_similarite: float = 0.75) -> pd.DataFrame:
    resultats = pd.concat(
        [evaluer_retrieval(df_eval, l, seuil_similarite=seuil_similarite) for l in LANGUES_CORPUS],
        ignore_index=True,
    )
    if resultats.empty:
        print("Aucun resultat de retrieval a rapporter.")
        return resultats
    print(f"=== Evidence-Hit@{NB_CANDIDATS_INITIAUX} (FAISS) et Evidence-Hit@{NB_DOCS_FINAUX} (apres reranking), "
          f"par langue -- similarite semantique >= {seuil_similarite} (voir correctif P1) ===")
    print(resultats.groupby("langue")[["hit_at_k_faiss", "hit_at_k_rerank"]].mean().round(3))
    print(f"\nGlobal : hit_faiss={resultats['hit_at_k_faiss'].mean():.1%}  "
          f"hit_rerank={resultats['hit_at_k_rerank'].mean():.1%}")
    # AJOUT (2026-11-04) : MRR/nDCG au seuil fige, maintenant que le rang est stocke (voir
    # evaluer_retrieval ci-dessus et _calculer_mrr_ndcg, section 17 bis).
    _mrr_ndcg_fige = _calculer_mrr_ndcg(resultats, seuil_similarite)
    print(f"MRR@{NB_CANDIDATS_INITIAUX} (FAISS) = {_mrr_ndcg_fige['mrr_faiss']:.3f}  "
          f"nDCG@{NB_CANDIDATS_INITIAUX} (FAISS) = {_mrr_ndcg_fige['ndcg_faiss']:.3f}")
    print(f"MRR@{NB_DOCS_FINAUX} (rerank)  = {_mrr_ndcg_fige['mrr_rerank']:.3f}  "
          f"nDCG@{NB_DOCS_FINAUX} (rerank)  = {_mrr_ndcg_fige['ndcg_rerank']:.3f}")
    print("\nDistribution des similarites max (candidats), pour calibrer/verifier le seuil :")
    print(resultats["similarite_max_candidats"].describe().round(3))
    return resultats


def _valider_seuil_similarite(resultats_retrieval: pd.DataFrame, seuil: float = 0.75,
                               n_echantillon: int = 15) -> pd.DataFrame:
    """Aide a la validation manuelle du seuil (regle de l'audit : justifier la methode de
    validation de toute amelioration proposee). Retourne un echantillon de claims dont la
    similarite est proche du seuil (+/- 0.05) -- a relire manuellement (claim, evidence
    attendue, evidence retrouvee via kb.rechercher) pour juger si le seuil separe bien les
    bonnes/mauvaises reponses. Ajuster seuil_similarite dans evaluer_retrieval si besoin."""
    proche_seuil = resultats_retrieval[(resultats_retrieval["similarite_max_candidats"] - seuil).abs() < 0.05]
    echantillon = proche_seuil.sample(min(n_echantillon, len(proche_seuil)), random_state=42)
    print(f"{len(echantillon)} exemples proches du seuil ({seuil - 0.05:.2f}-{seuil + 0.05:.2f}) a inspecter :")
    print(echantillon[["langue", "id", "similarite_max_candidats"]].to_string(index=False))
    return echantillon


# ---- 2. Recalibration de la confiance (isotonic regression) ----
# NOTE (2026-10-26) : entrainer_recalibration_confiance (qui s'entrainait sur la
# validation) a ete retiree -- plus aucune cellule ne produit de resultats de validation
# pour l'alimenter (suppression de la section 6, demande explicite de l'auteur).
# appliquer_recalibration reste utilisee avec modele=None desormais systematique.

def appliquer_recalibration(resultats: pd.DataFrame, modele: Optional[IsotonicRegression]) -> pd.DataFrame:
    resultats = resultats.copy()
    masque = ~resultats["verdict_predit"].isin(["erreur", "erreur_quota"])
    resultats["confiance_recalibree"] = np.nan
    # CORRECTIF (2026-10-26, suite a la suppression de la phase de validation) : modele
    # est desormais TOUJOURS None (plus aucune cellule n'entraine de modele de
    # recalibration) -- sans ce test, modele.predict(...) plantait avec AttributeError
    # plutot que d'afficher ce message.
    if modele is None:
        print("[recalibration ignorée] aucun modèle de recalibration disponible -- plus de "
              "phase de validation dans ce notebook. Seule la confiance brute est rapportée.")
        return resultats
    if int(masque.sum()) == 0:
        print("[recalibration ignorée] aucune ligne valide : tous les appels ont échoué.")
        return resultats
    resultats.loc[masque, "confiance_recalibree"] = modele.predict(resultats.loc[masque, "confiance"])
    return resultats


# ---- 3. Intervalles de confiance bootstrap sur l'accuracy ----

def bootstrap_accuracy_ci(resultats_valides: pd.DataFrame, n_bootstrap: int = 1000,
                           alpha: float = 0.05, random_state: int = 42):
    """Retourne (accuracy_observee, borne_basse, borne_haute) -- IC a (1-alpha) par
    bootstrap non parametrique sur les lignes de test."""
    rng = np.random.default_rng(random_state)
    correct = (resultats_valides["label_vrai"] == resultats_valides["verdict_predit"]).to_numpy()
    n = len(correct)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    tirages = rng.integers(0, n, size=(n_bootstrap, n))
    accuracies_bootstrap = correct[tirages].mean(axis=1)
    b, h = np.percentile(accuracies_bootstrap, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (correct.mean(), b, h)


# ---- 4. Test de McNemar (comparaison appariee de deux variantes du pipeline) ----

def test_mcnemar(resultats_a: pd.DataFrame, resultats_b: pd.DataFrame) -> dict:
    """Compare deux runs d'evaluation sur LE MEME jeu de test (jointure sur 'id'). Test
    binomial exact si peu de paires discordantes (<25, cas frequent ici vu la taille du
    corpus), sinon chi2 avec correction de continuite (convention standard de McNemar)."""
    # CORRECTIF (2026-09-12) : la colonne "id" n'existe pas dans les DataFrames
    # retournes par evaluer_pipeline/evaluer_sur_langue (seule "thread_id" existe,
    # ex. "eval-hausa-343") -- bug latent jamais declenche jusqu'ici, test_mcnemar
    # n'ayant encore jamais ete appele (P5 de l'audit). thread_id est un identifiant
    # unique par claim, stable entre plusieurs runs sur le MEME echantillon
    # (meme random_state=42 dans evaluer_sur_langue) -- cle de jointure correcte.
    fusion = resultats_a.merge(resultats_b, on="thread_id", suffixes=("_a", "_b"))
    correct_a = fusion["label_vrai_a"] == fusion["verdict_predit_a"]
    correct_b = fusion["label_vrai_b"] == fusion["verdict_predit_b"]
    n01 = int(((~correct_a) & correct_b).sum())
    n10 = int((correct_a & (~correct_b)).sum())
    n_discordant = n01 + n10
    if n_discordant == 0:
        return {"n01": n01, "n10": n10, "p_value": 1.0, "methode": "aucune paire discordante"}
    if n_discordant < 25:
        p, methode = binomtest(min(n01, n10), n_discordant, 0.5).pvalue, "binomial exact"
    else:
        statistique = (abs(n01 - n10) - 1) ** 2 / n_discordant
        p, methode = 1 - chi2.cdf(statistique, df=1), "chi2 (continuite)"
    return {"n01": n01, "n10": n10, "p_value": p, "methode": methode}


print("Fonctions 17 bis chargees : evaluer_retrieval/rapport_retrieval (P1 : similarite semantique, plus exact-match), "
      "appliquer_recalibration, "
      "bootstrap_accuracy_ci, test_mcnemar, _valider_seuil_similarite.")


# In[68]:


# --- Bootstrap PAR DOCUMENT (cluster) : IC de l'accuracy et de la différence entre variantes ---
def _valides(df): return df[~df["verdict_predit"].isin(["erreur", "erreur_quota"])]

def bootstrap_accuracy_cluster(res: pd.DataFrame, n_boot: int = N_BOOTSTRAP, alpha: float = 0.05, seed: int = SEED_GLOBAL):
    """(accuracy, bas, haut) ; on rééchantillonne les DOCUMENTS (instance_id), pas les lignes."""
    df = _valides(res)
    if df.empty: return (float("nan"),) * 3
    ok = (df["label_vrai"] == df["verdict_predit"]).astype(float)
    par_doc = ok.groupby(df["instance_id"]).agg(["sum", "count"])
    s, n = par_doc["sum"].to_numpy(), par_doc["count"].to_numpy()
    if len(s) < 20:
        print(f"[attention] seulement {len(s)} documents : IC par document peu fiable (peu de clusters).")
    rng = np.random.default_rng(seed)
    tir = rng.integers(0, len(s), size=(n_boot, len(s)))
    accs = s[tir].sum(axis=1) / n[tir].sum(axis=1)
    b, h = np.percentile(accs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(s.sum() / n.sum()), float(b), float(h))

def bootstrap_difference_cluster(res_a: pd.DataFrame, res_b: pd.DataFrame, n_boot: int = N_BOOTSTRAP, seed: int = SEED_GLOBAL):
    """Différence d'accuracy (B - A) appariée sur thread_id, IC par rééchantillonnage des documents.
    Si l'IC exclut 0, la différence est significative au niveau documentaire."""
    f = _valides(res_a).merge(_valides(res_b), on="thread_id", suffixes=("_a", "_b"))
    if f.empty: return (float("nan"),) * 3
    d = ((f["label_vrai_b"] == f["verdict_predit_b"]).astype(float) - (f["label_vrai_a"] == f["verdict_predit_a"]).astype(float))
    par_doc = d.groupby(f["instance_id_a"]).agg(["sum", "count"])
    s, n = par_doc["sum"].to_numpy(), par_doc["count"].to_numpy()
    if len(s) < 20:
        print(f"[attention] seulement {len(s)} documents : IC par document peu fiable (peu de clusters).")
    rng = np.random.default_rng(seed)
    tir = rng.integers(0, len(s), size=(n_boot, len(s)))
    diffs = s[tir].sum(axis=1) / n[tir].sum(axis=1)
    b, h = np.percentile(diffs, [2.5, 97.5])
    return (float(s.sum() / n.sum()), float(b), float(h))

def _calculer_mrr_ndcg(res_retrieval: pd.DataFrame, seuil: float) -> dict:
    """MRR et nDCG a un seuil donne, a partir du rang stocke par evaluer_retrieval (section 17,
    colonnes rang_candidats/rang_rerank -- CORRECTIF 2026-11-04, limite #4 de la section 11 :
    "MRR/nDCG non calcules, rang non stocke").

    Convention de pertinence (IDENTIQUE a celle deja utilisee par hit_at_k, rien de nouveau) :
    un seul candidat est jugé pertinent par requete -- celui dont la similarite a l'evidence
    attendue est maximale, ET SEULEMENT SI cette similarite depasse seuil (sinon la requete ne
    contribue aucun gain, comme un hit_at_k=False). reciprocal rank = 1/rang si hit, 0 sinon.

    nDCG binaire avec un SEUL document pertinent par requete : IDCG = 1/log2(1+1) = 1 (le cas
    ideal placerait ce document en rang 1), donc nDCG = DCG/IDCG se simplifie en 1/log2(rang+1)
    si hit, 0 sinon -- MEME valeur que le reciprocal rank pour rang=1, mais penalise moins vite
    les rangs eloignes qu'un simple 1/rang (propriete standard de nDCG vs MRR, PAS un choix
    arbitraire de ce notebook)."""
    def _rr_ndcg(col_hit: str, col_rang: str) -> tuple:
        hits = res_retrieval[col_hit].to_numpy()
        rangs = res_retrieval[col_rang].to_numpy()
        rr = np.where(hits & ~pd.isna(rangs), 1.0 / np.where(pd.isna(rangs), 1, rangs), 0.0)
        ndcg = np.where(hits & ~pd.isna(rangs), 1.0 / np.log2(np.where(pd.isna(rangs), 1, rangs) + 1), 0.0)
        return float(rr.mean()), float(ndcg.mean())

    mrr_faiss, ndcg_faiss = _rr_ndcg("hit_at_k_faiss", "rang_candidats")
    mrr_rerank, ndcg_rerank = _rr_ndcg("hit_at_k_rerank", "rang_rerank")
    return {"mrr_faiss": mrr_faiss, "ndcg_faiss": ndcg_faiss,
            "mrr_rerank": mrr_rerank, "ndcg_rerank": ndcg_rerank}


def mrr_et_hits(res_retrieval: pd.DataFrame, seuil: float):
    """Evidence-Hit@k a un seuil donne (a fixer sur la VALIDATION), complete par MRR/nDCG au
    meme seuil (voir _calculer_mrr_ndcg ci-dessus -- CORRECTIF 2026-11-04, le rang est desormais
    stocke par evaluer_retrieval, cette fonction ne se limite plus aux seuls hits)."""
    resultat = {"hit_faiss": float((res_retrieval["similarite_max_candidats"] >= seuil).mean()),
                "hit_rerank": float((res_retrieval["similarite_max_rerank"] >= seuil).mean())}
    resultat.update(_calculer_mrr_ndcg(res_retrieval, seuil))
    return resultat

print("bootstrap_accuracy_cluster / bootstrap_difference_cluster chargés (unité = document).")

# L'ancien bootstrap_accuracy_ci rééchantillonnait les LIGNES (trop optimiste : les langues d'un même claim sont corrélées).
# Tous les appelants (rapports, comparaison de modèles) passent désormais par le bootstrap PAR DOCUMENT.
_bootstrap_accuracy_ci_ligne = bootstrap_accuracy_ci
def bootstrap_accuracy_ci(resultats_valides, *args, **kwargs):
    if "instance_id" in resultats_valides.columns:
        return bootstrap_accuracy_cluster(resultats_valides)
    print("[avertissement] pas de colonne instance_id : bootstrap par LIGNE (IC trop étroit, à ne pas rapporter).")
    return _bootstrap_accuracy_ci_ligne(resultats_valides, *args, **kwargs)


# ## 9. Configuration freeze

# In[69]:


# ============================================================================
# GEL : on enregistre la configuration retenue, puis on verrouille.
# Après cette cellule, plus AUCUN paramètre ne doit changer en fonction du test.
# ============================================================================
CONFIG_FINALE = {
    "modele_llm": MODEL, "modele_embeddings": MODELE_EMBEDDINGS, "modele_reranker": MODELE_RERANKER,
    "modele_traduction": MODELE_NLLB, "langues": LANGUES_CORPUS,
    "nb_candidats": NB_CANDIDATS_INITIAUX, "nb_docs_finaux": NB_DOCS_FINAUX,
    "seuil_confiance_rerank": SEUIL_CONFIANCE_RERANK, "seuil_repli": SEUIL_ACTIVATION_REPLI_CROSS_LINGUE,
    "seuil_commonlingua": SEUIL_CONFIANCE_HEURISTIQUE, "marge_commonlingua": SEUIL_ECART_AMBIGU,
    "rerank_evidence_seule": RERANK_SUR_EVIDENCE_SEULE, "seuil_similarite_retrieval": globals().get("SEUIL_SIMILARITE_RETENU"), "seuil_similarite_source": globals().get("SEUIL_SIMILARITE_SOURCE"),
    "max_appels_outil": MAX_APPELS_OUTIL, "afficher_label_kb": AFFICHER_LABEL_KB, "kb_mode": KB_MODE, "taille_chunk_corpus": TAILLE_CHUNK_CORPUS, "chevauchement_chunk_corpus": CHEVAUCHEMENT_CHUNK_CORPUS, "temperature_llm": 0, "seed": SEED_GLOBAL,
    "seuil_echec_technique_max": SEUIL_ECHEC_TECHNIQUE_MAX, "n_bootstrap": N_BOOTSTRAP,
    "environnement": ENV_INFO, "split": _manifeste,
    # RAFFINEMENT (audit du 2026-10-12) : trace dans la config gelee les langues ou le
    # corpus ouvert est retombe sur les passages d'evidence (pas de colonne *_document) --
    # jusqu'ici signale seulement par un print a la construction de kb (section 4.), donc
    # invisible dans l'audit trail si la sortie console n'est pas conservee.
    "langues_sans_document_source": list(getattr(kb, "sans_document", [])),
}
assert (KB_MODE == "corpus_ouvert") or CONFIG_FINALE["seuil_similarite_retrieval"] is not None, (
    "Seuil de similarité non fixé (mode memoire_fermee) -- fixer SEUIL_SIMILARITE_RETENU avant de geler.")
json.dump(CONFIG_FINALE, open("/kaggle/working/config_finale.json", "w"), indent=2, ensure_ascii=False, default=str)
CONFIG_GELEE = True
print("Configuration gelée et enregistrée : /kaggle/working/config_finale.json")


# ## 10. Final test — ONE RUN ONLY
# 
# The test is refused if the configuration is not frozen, or if it has already been run (lock file). Do not modify any parameter after seeing these results.

# In[70]:


CHEMIN_TEST = "/kaggle/working/resultats_test_final.csv"
# CORRECTIF (audit du 2026-10-13) : sur Kaggle, un redemarrage de kernel (timeout de
# session, "Save & Run All" qui repart d'un kernel neuf...) vide les variables Python
# (resultats_test) mais PAS les fichiers sur /kaggle/working/ -- le verrou ET le CSV de
# resultats survivent. Avant ce correctif, relancer cette cellule apres un tel
# redemarrage se heurtait au verrou (comportement VOULU : on ne reevalue jamais le test
# deux fois) mais ne laissait aucun moyen de recuperer resultats_test pour les cellules
# suivantes -- NameError en cascade plus bas. On ne relance JAMAIS evaluer_pipeline ici
# quand le verrou est present : on recharge simplement les resultats deja obtenus et
# deja verrouilles, depuis le meme fichier que evaluer_pipeline aurait utilise.
if os.path.exists(TEST_LOCK_FILE):
    if not os.path.exists(CHEMIN_TEST):
        raise RuntimeError(
            f"État incohérent : {TEST_LOCK_FILE} existe mais {CHEMIN_TEST} est absent. "
            "Le verrou n'est normalement posé qu'après l'écriture complète du fichier de "
            "résultats (voir evaluer_pipeline) -- vérifier manuellement avant de "
            "continuer. Ne pas supprimer le verrou pour contourner ce message sans avoir "
            "compris pourquoi le fichier de résultats a disparu.")
    resultats_test = ajouter_instance_id(_charger_checkpoint_deduplique(CHEMIN_TEST), pd.read_csv(FICHIER_EVALUATION))
    print(f"Test déjà exécuté (verrou présent) : résultats rechargés depuis {CHEMIN_TEST} "
          "sans relancer le pipeline -- le protocole \"une seule exécution\" reste respecté.")
else:
    resultats_test = evaluer_pipeline(jeu="test", n_echantillon_par_langue=None, n_workers=1, chemin_sauvegarde=CHEMIN_TEST)  # n_workers=1 (2026-10-30) : reduit les pics de debit, donc la frequence des 429
rapport_metriques(resultats_test)          # bloqué si taux d'échec technique > seuil préenregistré
calculer_calibration(resultats_test)       # ECE (confiance brute)


# In[71]:


# --- Garde-fou : le test doit être exploitable avant tout calcul de résultats ---
_taux_test = taux_echec_technique(resultats_test)
if _taux_test > SEUIL_ECHEC_TECHNIQUE_MAX:
    print(resultats_test["verdict_predit"].value_counts())
    raise RuntimeError(
        f"Test inexploitable : {_taux_test:.1%} d'échecs techniques (seuil {SEUIL_ECHEC_TECHNIQUE_MAX:.0%}). "
        "Si 'erreur_quota' domine : attendre la réinitialisation du quota puis relancer la cellule du test "
        "(les lignes réussies sont conservées, les échecs sont retentés). Si 'erreur' domine : lire le message d'erreur.")
# --- Résultats finaux : accuracy, IC par document, recalibration (entraînée sur la validation) ---
_a, _b, _h = bootstrap_accuracy_cluster(resultats_test)
print(f"Accuracy test : {_a:.1%}  [IC95% par document : {_b:.1%} - {_h:.1%}]")
for _lg, _g in _valides(resultats_test).groupby("langue"):
    _a2, _b2, _h2 = bootstrap_accuracy_cluster(_g)
    print(f"  {_lg}: {_a2:.1%} [{_b2:.1%} - {_h2:.1%}] (n={len(_g)}, documents={_g['instance_id'].nunique()})")

# Garde-fou : plus aucune cellule n'entraine de modele de recalibration depuis la
# suppression de la section de validation -- sans cette ligne, _modele_recalibration
# serait un NameError pur et simple plutot qu'une recalibration simplement absente
# (deja tolere par appliquer_recalibration ci-dessus).
_modele_recalibration = globals().get("_modele_recalibration")
resultats_test = appliquer_recalibration(resultats_test, _modele_recalibration)
print("\nECE AVANT recalibration :"); calculer_calibration(resultats_test.drop(columns=["confiance_recalibree"]))
print("ECE APRÈS recalibration (modèle entraîné sur la validation) :")
calculer_calibration(resultats_test.drop(columns=["confiance"]).rename(columns={"confiance_recalibree": "confiance"}))
print("\nRapporter les DEUX ECE, y compris si la recalibration n'améliore rien.")


# In[72]:


tracer_rapport_complet(resultats_test, "Test (confiance brute, avant recalibration)")

_calib_avant = calculer_calibration(resultats_test.drop(columns=["confiance_recalibree"]))
_calib_apres = calculer_calibration(resultats_test.drop(columns=["confiance"]).rename(columns={"confiance_recalibree": "confiance"}))
if not _calib_avant.empty and not _calib_apres.empty:
    _ece_avant = (_calib_avant["ecart_abs"] * _calib_avant["n"]).sum() / _calib_avant["n"].sum()
    _ece_apres = (_calib_apres["ecart_abs"] * _calib_apres["n"]).sum() / _calib_apres["n"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for ax, calib, titre, ece in [(axes[0], _calib_avant, "AVANT recalibration", _ece_avant),
                                   (axes[1], _calib_apres, "APRÈS recalibration", _ece_apres)]:
        ax.plot([0, 1], [0, 1], linestyle="--", color="#767676", label="calibration parfaite")
        ax.scatter(calib["confiance_moyenne"], calib["accuracy_observee"], s=calib["n"] * 3,
                   color=_PALETTE_RESULTATS[0], alpha=0.8, label="bins observes")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Confiance moyenne")
        ax.set_title(f"{titre}\nECE = {ece:.3f}")
    axes[0].set_ylabel("Accuracy observee"); axes[0].legend(frameon=False)
    plt.tight_layout(); plt.show()

    fig, ax = plt.subplots(figsize=(3.5, 4))
    ax.bar(["avant", "après"], [_ece_avant, _ece_apres], color=[_PALETTE_RESULTATS[3], _PALETTE_RESULTATS[2]])
    ax.set_ylabel("ECE"); ax.set_title("ECE avant / après recalibration (test)")
    plt.tight_layout(); plt.show()


# In[73]:


# Retrieval sur le test. Corpus ouvert : Doc-Hit/MRR exacts (aucun seuil). Mémoire fermée : Evidence-Hit au seuil figé.
if KB_MODE == "corpus_ouvert":
    _res_retrieval_test = rapport_retrieval_ouvert(pd.read_csv(FICHIER_EVALUATION))
else:
    _res_retrieval_test = rapport_retrieval(pd.read_csv(FICHIER_EVALUATION), seuil_similarite=CONFIG_FINALE["seuil_similarite_retrieval"])
    # Si le seuil n'a pas été validé par annotation, rapporter la SENSIBILITÉ plutôt qu'un seul chiffre :
    if CONFIG_FINALE.get("seuil_similarite_source") != "annotation_humaine_validation":
        for _t in SEUILS_SENSIBILITE:
            print(f"seuil={_t:.2f}", {k_: f"{v:.1%}" for k_, v in mrr_et_hits(_res_retrieval_test, _t).items()})



# In[74]:


tracer_retrieval(_res_retrieval_test, "Test")


# ### Results visualizations
# 
# **Update of 2026-10-28**: the charts (confusion matrix, per-language accuracy, reliability diagram, retrieval quality) are now displayed directly after the official TEST result earlier in the notebook (the only result that now exists -- no more "validation" or recalibration, see section 2 bis and Appendix A, entry 15), via the `tracer_rapport_complet`/`tracer_retrieval` functions defined in section 4 bis. The cell that used to follow here (carried over from V1, limited to the test, with no per-language confidence interval) has been removed to avoid duplication -- its content is entirely covered, and improved upon, by the charts already shown above.

# ## 10 bis. Ablation — effect of back-translation augmentation (`memoire_fermee` mode)
# 
# **What follows is a separate exploratory study, NOT the official result above.** The official result (`KB_MODE="corpus_ouvert"`, locked by `TEST_LOCK_FILE`/`CONFIG_GELEE`, section 9-10) is untouched by anything in this section: its KB is built from *document passages*, never modified by the augmentation (which only touches claims, see section 1 ter). The augmentation can therefore only have an effect in `memoire_fermee` mode (KB = train claims+evidence), where it is tested HERE as an ablation.
# 
# **Protocol**: two `memoire_fermee` KBs are built — one from the train set as produced in section 1 bis (not augmented), the other from the train set augmented 100% by back-translation (section 1 ter) — then evaluated on the **same test set**, never augmented. The comparison thus isolates the effect of the augmentation itself (not merely the effect of switching to `memoire_fermee`, which remains a separate design choice, see section 11). `evaluer_pipeline` (reserved for the official test, lock + frozen config) is not used here: this ablation calls `evaluer_sur_langue` directly, with a dedicated save file, distinct from `resultats_test_final.csv`, so as never to interfere with the official result.

# In[75]:


# --- Ablation : construction des deux KB "mémoire fermée" (train NON augmenté vs augmenté 100%) ---
# NB : le suffixe "_30"/"_augmente_30" dans les noms de variables ci-dessous est un residu
# de nommage (budget initialement 30%, releve a 100% le 2026-11-03) -- SANS incidence sur
# le comportement : la valeur reelle utilisee est bien CIBLE_AUGMENTATION_GLOBALE=1.00
# (section 1 ter), pas 30%. Non renomme pour limiter le risque d'erreur a l'approche du
# depot du memoire ; a signaler si le code est relu de pres.
# N'affecte jamais `kb` tel que figé par la section 4/9 pour le résultat officiel : sauvegardé
# ici avant toute redirection, restauré explicitement en fin de section (cellule suivante).
_kb_principal_officiel = kb  # corpus_ouvert, résultat officiel -- jamais réassigné ci-dessous sans restauration

_chemin_train_augmente_30 = os.path.join(base_output, "dataset_train_80_augmente_final.csv")
assert os.path.exists(_chemin_train_augmente_30), (
    f"{_chemin_train_augmente_30} introuvable -- la section 1 ter (augmentation) doit avoir "
    "été exécutée avant cette section."
)

# Anti-fuite : le test de l'ablation est EXACTEMENT le fichier de test officiel (_chemin_test_v2,
# jamais augmenté, jamais réécrit) -- on revérifie qu'aucun document de ce test ne se retrouve
# dans l'une ou l'autre des deux KB d'ablation (le suffixe _syntheticbt des lignes augmentées ne
# peut de toute façon jamais correspondre à un instance_id du test, mais on le revérifie quand même).
_ids_test_officiel = set(pd.read_csv(_chemin_test_v2)["instance_id"].astype(str))
for _chemin_kb_ablation in (_chemin_train_v2, _chemin_train_augmente_30):
    _ids_kb_ablation = set(pd.read_csv(_chemin_kb_ablation)["instance_id"].astype(str))
    assert not (_ids_kb_ablation & _ids_test_officiel), f"Fuite test -> KB ablation ({_chemin_kb_ablation})"
print("[Ablation] Vérification anti-fuite (train non augmenté et train augmenté 100% vs test) : OK.")

print(f"[Ablation] KB mémoire fermée (train NON augmenté) : {_chemin_train_v2}")
print(f"[Ablation] KB mémoire fermée (train augmenté 100%) : {_chemin_train_augmente_30}")
kb_memoire_fermee_non_augmente = BaseConnaissancesMultilingue([_chemin_train_v2])
kb_memoire_fermee_augmente_30 = BaseConnaissancesMultilingue([_chemin_train_augmente_30])
print("Langues indexées (non augmenté) :", list(kb_memoire_fermee_non_augmente.index_par_langue.keys()))
print("Langues indexées (augmenté 100%) :", list(kb_memoire_fermee_augmente_30.index_par_langue.keys()))


# In[76]:


# --- Évaluation de l'ablation (bypass volontaire de evaluer_pipeline, réservée au test
# officiel verrouillé une seule fois) : même moteur (evaluer_sur_langue / _evaluer_une_ligne,
# même retry/backoff 429), même fichier de test, mais chemin_sauvegarde dédié distinct de
# CHEMIN_TEST pour ne jamais écrire dans resultats_test_final.csv ni y toucher.
_df_test_ablation = pd.read_csv(FICHIER_EVALUATION)  # même test que le résultat officiel, non augmenté

# Quota (plan gratuit) : cette section réévalue le test EN ENTIER deux fois (non
# augmenté + augmenté), en plus du test officiel -- de loin la section la plus coûteuse du
# notebook. N_ECHANTILLON_ABLATION=None = test complet (recommandé si le temps/quota le
# permet). Sous contrainte de calendrier/quota, régler ici un entier (ex. 15-20) pour évaluer
# sur un sous-échantillon STRATIFIÉ par langue au lieu du test complet -- à déclarer
# explicitement comme limite dans le mémoire si utilisé ("ablation évaluée sur un
# sous-échantillon pour contrainte de quota API"), jamais présenté comme le test complet.
# Ne modifie jamais le test officiel (section 10), qui reste toujours évalué en entier.
N_ECHANTILLON_ABLATION = None  # None = test complet ; sinon un entier (claims/langue)

def _evaluer_ablation(kb_a_utiliser, nom_run: str) -> pd.DataFrame:
    global kb
    kb = kb_a_utiliser  # rechercher_connaissances (section 11) lit `kb` par nom global
    _chemin_sauvegarde = f"/kaggle/working/resultats_ablation_{nom_run}.csv"
    _resultats = pd.concat([
        evaluer_sur_langue(langue, _df_test_ablation, n_echantillon=N_ECHANTILLON_ABLATION, n_workers=1,
                           chemin_sauvegarde=_chemin_sauvegarde)
        for langue in LANGUES_CORPUS], ignore_index=True)
    return ajouter_instance_id(_resultats, _df_test_ablation)

print("[Ablation] Évaluation (train NON augmenté)...")
resultats_ablation_non_augmente = _evaluer_ablation(kb_memoire_fermee_non_augmente, "memoire_fermee_non_augmente")
rapport_metriques(resultats_ablation_non_augmente)

print("\n[Ablation] Évaluation (train augmenté 100%)...")
resultats_ablation_augmente_30 = _evaluer_ablation(kb_memoire_fermee_augmente_30, "memoire_fermee_augmente_30")
rapport_metriques(resultats_ablation_augmente_30)

kb = _kb_principal_officiel  # restauration IMMÉDIATE : aucune cellule suivante ne doit utiliser une KB d'ablation
print("\n[Ablation] `kb` restaurée au résultat officiel (corpus_ouvert) après évaluation de l'ablation.")


# In[77]:


# --- Comparaison statistique : l'augmentation apporte-t-elle un gain en mode mémoire fermée ? ---
_acc_na, _b_na, _h_na = bootstrap_accuracy_cluster(resultats_ablation_non_augmente)
_acc_a30, _b_a30, _h_a30 = bootstrap_accuracy_cluster(resultats_ablation_augmente_30)
print(f"Mémoire fermée, train NON augmenté : {_acc_na:.1%} [IC95% par document : {_b_na:.1%} - {_h_na:.1%}]")
print(f"Mémoire fermée, train augmenté 100% : {_acc_a30:.1%} [IC95% par document : {_b_a30:.1%} - {_h_a30:.1%}]")

_diff, _diff_b, _diff_h = bootstrap_difference_cluster(resultats_ablation_non_augmente, resultats_ablation_augmente_30)
_signif = "significative" if (_diff_b > 0 or _diff_h < 0) else "NON significative"
print(f"\nDifférence (augmenté 100% − non augmenté) : {_diff:+.1%} [IC95% {_diff_b:+.1%} - {_diff_h:+.1%}] "
      f"-> {_signif} au niveau documentaire.")

fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.bar(["Non augmenté", "Augmenté 100%"], [_acc_na, _acc_a30],
       yerr=[[_acc_na - _b_na, _acc_a30 - _b_a30], [_h_na - _acc_na, _h_a30 - _acc_a30]],
       capsize=6, color=["#95a5a6", "#27ae60"])
ax.set_ylabel("Accuracy (test, mode mémoire fermée)")
ax.set_ylim(0, 1)
ax.set_title("Ablation : effet de l'augmentation par rétro-traduction\n(IC95% par document)", fontsize=10)
plt.tight_layout(); plt.show()

print("\nAccuracy par langue, non augmenté -> augmenté 100% :")
for _lg in LANGUES_CORPUS:
    _g_na = resultats_ablation_non_augmente[resultats_ablation_non_augmente["langue"] == _lg]
    _g_a30 = resultats_ablation_augmente_30[resultats_ablation_augmente_30["langue"] == _lg]
    if _g_na.empty or _g_a30.empty:
        continue
    _a1, _, _ = bootstrap_accuracy_cluster(_g_na)
    _a2, _, _ = bootstrap_accuracy_cluster(_g_a30)
    print(f"  {_lg}: {_a1:.1%} -> {_a2:.1%} ({_a2 - _a1:+.1%})")


# **How to read this ablation**: exploratory result, NOT protected by `TEST_LOCK_FILE`/`CONFIG_GELEE` (reserved for the official `corpus_ouvert` result only, above) — can be recomputed without invalidating the preregistered protocol. The test re-evaluated here is deliberately the same small official test set (same size limits/wide CIs, see section 11). If the confidence interval of the difference includes 0, back-translation augmentation does not deliver a demonstrated document-level gain in this setting — a negative result remains a result to be reported as such in the thesis, not hidden.

# ## 11. Limitations (to be carried over into the thesis)
# 
# - **Test size**: small official test set; wide confidence intervals. Unit of uncertainty = document.
# - **No recalibration**: no validation set has existed in this notebook since 2026-10-20 (and no trace of one, even as an alias, since 2026-10-28); only the raw ECE (self-reported, non-recalibrated confidence) is reported.
# - **LLM confidence**: a self-reported value, not an a priori calibrated probability.
# - **Retrieval**: Evidence-Hit@k (`memoire_fermee` mode, ablation) is based on bge-m3 similarity (same model family as the retriever); not human ground truth. MRR and nDCG are now computed (2026-11-04), from the rank of the candidate most similar to the expected evidence within the list already ranked by the retriever/reranker -- a single candidate judged relevant per query, the same convention as Evidence-Hit@k. For the official result (`corpus_ouvert`), Doc-Hit@k and MRR were already computed exactly (no threshold, no judgment similarity) back in section 4 bis -- this limitation therefore only concerned the `memoire_fermee` ablation, not the thesis's main result.
# - **Nature of the KB**: it is indexed by CLAIM (search for nearby claims), and the associated evidence is then read; without masking, the nearby claim's label would be a hint toward the verdict. The main system masks this label (`AFFICHER_LABEL_KB=False`); the variant with the label shown is an ablation.
# - **Knowledge-base design choice** (`KB_MODE`): in the open-corpus setting, the documents behind the evaluated claims are present in the passage corpus (without claims or labels), as in a retrieval + verification setting; this is not a label leak, but it measures something different from generalization to unseen documents (`memoire_fermee` mode). AfrIFact's exact protocol has only been read from its abstract: to be confirmed against the paper.
# - **Statistical unit**: the 11 languages are translations of the same claims; the independent sample size is the number of claims (and of documents for the CIs), not the number of rows.
# - **Translation**: AfriNLLB quality not evaluated for Igbo and Twi (fine-tuning documented for Wolof/Hausa/Yoruba only).
# - **Low-count languages**: all AfrIFact languages are evaluated, but languages poorly represented in train or test (see the count table, section 2 bis) give very uncertain estimates; per-language results should be read alongside their per-document CI.
# - **Translation and detection**: coverage varies by language (Twi/Akan, Oromo/gaz, Swahili modeled via a variant or macrolanguage); quality not evaluated for most languages other than Wolof/Hausa/Yoruba.
# - **Back-translation augmentation (NLLB-200, 100% budget)**: integrated and tested as an ablation in `memoire_fermee` mode (section 10 bis); it cannot have any effect on the official `corpus_ouvert` result above, whose KB is built from document passages, never touched by an augmentation that only modifies claims. Augmentation on the FakeCovid dataset (a dataset distinct from AfrIFact-Health) remains an unrealized perspective (Appendix B).
# - **API**: dependency on a single provider (OpenRouter, since 2026-11-04 -- a return after a brief Gemini episode, card payment accepted); pay-per-token (no fixed daily cap once credit is loaded), but routing to a third-party host of the same model (Cerebras, Fireworks, Together, DeepInfra...) is not guaranteed to be identical to the original direct Groq hosting -- in particular for support of `method="json_schema", strict=True` and for the frequency of the `tool_use_failed` bug documented on gpt-oss-120b/20b, still possible depending on which host OpenRouter selects for a given request.
# - **Source traceability (point #5 of the review, 2026-10-29)**: the AfrIFact-Health corpus as supplied contains no URL, no publishing organization, and no publication/update date (`COLONNES_METADATA_OPTIONNELLES` remains empty in practice, verified directly against `dataset_train_80.csv`, the current split's training file -- same source corpus as the old `dataset_train_90.csv`, hence the same finding); the `source` column only contains an old split label (`train`/`test`/`validation`), not an actual provenance. The only traceability available is the source document itself (`{language}_document`) and its `instance_id` — the extracted subject (`_extraire_sujet_document`) serves as a readable identifier for the cited passage, never as proof of editorial authority or of the source's currency. This is a data limitation that cannot be fixed without external enrichment of the corpus, not a pipeline bug.

# ## 11 bis. Post-hoc analysis: refutes→supports errors and faithfulness
# 
# Added on 2026-10-14, at the user's request, as a complement to section 11 (Limitations). None of the cells below modify or rerun the frozen test (section 10) -- the thesis's official metrics remain those of sections 10/11. Two parts:
# 
# 1. **Qualitative + faithfulness analysis** of genuinely `refutes` claims that the system flipped to `supports` (the most serious failure mode, see `resultats-finaux-v2-corpus-ouvert.md`): only `verdict_predit`/`confiance` are saved in `resultats_test_final.csv`, never the justification or the evidence used -- so the evaluation graph is re-invoked on the SAME already-scored claims, solely to retrieve this text. The official verdict remains the one already recorded.
# 

# In[78]:


# --- 11 bis.1 Analyse qualitative : claims refutes inverses en supports -------------------
# Reutilise resultats_test (deja en memoire, section 10) -- ne relit jamais le test depuis
# zero, ne modifie ni resultats_test_final.csv ni TEST_LOCK_FILE.
_erreurs_refutes_vers_supports = resultats_test[
    (resultats_test["label_vrai"] == "refutes") & (resultats_test["verdict_predit"] == "supports")
].reset_index(drop=True)
print(f"{len(_erreurs_refutes_vers_supports)} cas refutes->supports sur {len(resultats_test)} lignes de test.")

# Groupe de contraste : cas refutes CORRECTEMENT detectes (meme taille si possible) -- pour
# tester si les erreurs s'accompagnent de justifications moins fondees (voir 11 bis.2).
_corrects_refutes = resultats_test[
    (resultats_test["label_vrai"] == "refutes") & (resultats_test["verdict_predit"] == "refutes")
]
_n_contraste = min(len(_erreurs_refutes_vers_supports), len(_corrects_refutes))
_contraste_refutes = (
    _corrects_refutes.sample(n=_n_contraste, random_state=SEED_GLOBAL).reset_index(drop=True)
    if _n_contraste else _corrects_refutes.iloc[0:0]
)
print(f"Groupe de contraste (refutes correctement detectes) : {len(_contraste_refutes)} cas.")


def _recuperer_trace_qualitative(ligne) -> dict:
    """Re-invoque le graphe d'evaluation (sans checkpointer -- stateless, voir section 15)
    sur un claim DEJA note dans resultats_test_final.csv, uniquement pour recuperer le texte
    de justification et l'evidence utilisee (non sauvegardes par evaluer_pipeline, section
    17). Le verdict renvoye ici est un recalcul de controle (doit normalement reproduire
    verdict_predit, temperature=0) -- PAS une nouvelle mesure officielle."""
    resultat = graph_evaluation.invoke(
        {"message": ligne["claim"], "langue_cible": ligne["langue"]},
        config={"configurable": {"thread_id": f"{ligne['thread_id']}-qualitatif"}},
    )
    return {
        "thread_id": ligne["thread_id"], "langue": ligne["langue"], "claim": ligne["claim"],
        "label_vrai": ligne["label_vrai"], "verdict_predit_officiel": ligne["verdict_predit"],
        "verdict_recalcule": resultat.get("verdict"), "confiance_recalculee": resultat.get("confiance"),
        "justification": resultat.get("comparaison_claim_evidence"),
        "evidence_utilisee": "\n---\n".join(resultat.get("documents_utilises") or []),
        "preuves_contradictoires": resultat.get("preuves_contradictoires"),
    }


_traces_erreurs = [_recuperer_trace_qualitative(l) for _, l in _erreurs_refutes_vers_supports.iterrows()]
_traces_contraste = [_recuperer_trace_qualitative(l) for _, l in _contraste_refutes.iterrows()]
_df_traces_erreurs = pd.DataFrame(_traces_erreurs)
_df_traces_contraste = pd.DataFrame(_traces_contraste)

_desaccord_verdict = (
    (_df_traces_erreurs["verdict_recalcule"] != _df_traces_erreurs["verdict_predit_officiel"]).sum()
    if len(_df_traces_erreurs) else 0
)
if _desaccord_verdict:
    print(f"[attention] {_desaccord_verdict}/{len(_df_traces_erreurs)} verdicts recalcules different du verdict "
          "officiel (instabilite du LLM malgre temperature=0 -- a noter comme limite si persistant) ; "
          "le verdict OFFICIEL reste celui de resultats_test_final.csv, jamais celui recalcule ici.")

for _, _t in _df_traces_erreurs.head(5).iterrows():
    print(f"\n--- [{_t['langue']}] claim : {str(_t['claim'])[:200]}")
    print(f"    justification du systeme : {str(_t['justification'])[:400]}")
    print(f"    evidence utilisee (extrait) : {str(_t['evidence_utilisee'])[:400]}")

print(f"\n({len(_df_traces_erreurs)} cas d'erreur + {len(_df_traces_contraste)} cas de contraste captures -- "
      "voir 11 bis.2 pour le jugement de faithfulness, puis sauvegarde CSV complete.)")


# In[79]:


# --- 11 bis.2 Faithfulness (ancrage) : la justification est-elle fondee sur l'evidence citee ? ---
# LLM-juge dedie (reutilise le meme modele que le pipeline, sortie structuree) --
# proposition de la section 3.2 de propositions-ameliorations-scientifiques.md, jusqu'ici non
# implementee. Applique seulement aux cas captures en 11 bis.1 (erreurs + contraste), PAS a
# l'ensemble du test (cout API) : l'objectif est de comparer les deux groupes, pas de
# recalculer une metrique globale sur les 549 lignes.

class FaithfulnessOutput(BaseModel):
    """Schema du jugement de fidelite (faithfulness) : la JUSTIFICATION est-elle strictement
    ancree dans l'EVIDENCE fournie, sans affirmation ajoutee ou inventee ?"""
    ancre: bool
    commentaire: str = Field(description="Une phrase expliquant le jugement, en citant si possible le passage problematique.")


llm_faithfulness = llm.with_structured_output(FaithfulnessOutput, method="json_schema", strict=True)

PROMPT_FAITHFULNESS_TEMPLATE = """Tu es un evaluateur strict de fidelite (faithfulness) pour un systeme de verification de faits sante.

On te donne une EVIDENCE (les passages de preuve effectivement utilises par le systeme) et une JUSTIFICATION (le texte produit par le systeme pour comparer une affirmation a cette evidence).

Ta seule tache : determiner si la JUSTIFICATION est strictement ANCREE dans l'EVIDENCE -- c'est-a-dire que chaque element factuel de la JUSTIFICATION peut etre retrouve, explicitement ou implicitement, dans l'EVIDENCE, sans information ajoutee ou inventee par le systeme.

EVIDENCE :
{evidence}

JUSTIFICATION :
{justification}

Reponds uniquement via le schema demande."""


def _juger_faithfulness(evidence, justification) -> dict:
    if not justification:
        return {"ancre": None, "commentaire": "Justification absente (echec technique ou donnee manquante)."}
    prompt = PROMPT_FAITHFULNESS_TEMPLATE.format(
        evidence=(evidence or "(aucune evidence capturee)")[:4000],
        justification=str(justification)[:1500],
    )
    try:
        jugement = llm_faithfulness.invoke([HumanMessage(content=prompt)])
        return jugement.model_dump()
    except Exception as erreur:
        print(f"[avertissement] Jugement de faithfulness echoue : {erreur}")
        return {"ancre": None, "commentaire": f"echec technique : {erreur}"}


def _ajouter_faithfulness(df_traces: pd.DataFrame, nom_groupe: str) -> pd.DataFrame:
    if df_traces.empty:
        print(f"[{nom_groupe}] aucun cas disponible.")
        return df_traces
    jugements = [
        _juger_faithfulness(ligne["evidence_utilisee"], ligne["justification"])
        for _, ligne in df_traces.iterrows()
    ]
    df_traces = df_traces.copy()
    df_traces["ancre"] = [j.get("ancre") for j in jugements]
    df_traces["commentaire_faithfulness"] = [j.get("commentaire") for j in jugements]
    _valides = df_traces["ancre"].notna()
    if _valides.any():
        _taux = df_traces.loc[_valides, "ancre"].mean()
        print(f"[{nom_groupe}] ancrage : {_taux:.0%} ({int(df_traces.loc[_valides, 'ancre'].sum())}/{int(_valides.sum())} juges)")
    else:
        print(f"[{nom_groupe}] aucun jugement valide.")
    return df_traces


_df_traces_erreurs = _ajouter_faithfulness(_df_traces_erreurs, "erreurs refutes->supports")
_df_traces_contraste = _ajouter_faithfulness(_df_traces_contraste, "contraste (refutes corrects)")

_df_traces_erreurs.to_csv("/kaggle/working/analyse_qualitative_refutes_vers_supports.csv", index=False)
_df_traces_contraste.to_csv("/kaggle/working/analyse_qualitative_refutes_contraste.csv", index=False)
print("\nTraces + jugements de faithfulness sauvegardes : "
      "analyse_qualitative_refutes_vers_supports.csv / _contraste.csv")
print("Rappel : comparer les DEUX taux d'ancrage (erreurs vs contraste) -- un ecart net suggererait que les "
      "justifications incorrectes sont moins fondees sur l'evidence, pas seulement que le verdict final differe. "
      f"Echantillon reduit ({len(_df_traces_erreurs)} vs {len(_df_traces_contraste)}) : a traiter comme un indice "
      "qualitatif pour le memoire, pas une metrique definitive.")


# In[80]:


_taux_ancrage = {}
for _nom_groupe, _df_traces in [("erreurs refutes->supports", _df_traces_erreurs), ("contraste (refutes corrects)", _df_traces_contraste)]:
    _valides_ancrage = _df_traces["ancre"].notna()
    if _valides_ancrage.any():
        _taux_ancrage[_nom_groupe] = _df_traces.loc[_valides_ancrage, "ancre"].mean()
if _taux_ancrage:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(list(_taux_ancrage.keys()), [v * 100 for v in _taux_ancrage.values()],
           color=[_PALETTE_RESULTATS[3], _PALETTE_RESULTATS[2]])
    ax.set_ylim(0, 105); ax.set_ylabel("Taux d'ancrage dans l'evidence (%)")
    ax.set_title("Faithfulness : justification ancrée dans l'evidence (erreurs vs contraste)")
    for i, (_k, _v) in enumerate(_taux_ancrage.items()):
        ax.text(i, _v * 100 + 2, f"{_v:.0%}", ha="center")
    plt.tight_layout(); plt.show()
else:
    print("Aucun jugement de faithfulness exploitable -- pas de graphique possible.")


# ## Appendix A — V1 → V2 changelog
# 
# 1. Groq key: never displayed again; outputs cleared; the `/kaggle/working` deletion cell removed.
# 2. Split: official test locked; documents **and** shared evidence removed from train/val; train/val split stratified by group; manifest + hashes.
# 3. **KB = train only** (V1 indexed train + validation).
# 4. Truncation budget computed on train (V1 used the whole corpus, test included).
# 5. `evaluer_pipeline(jeu=…)`: the test requires a frozen configuration and runs only once.
# 6. Safeguard: metrics not reported if technical failure rate > 2%.
# 7. Bootstrap and differences **per document** (V1 resampled rows).
# 8. Retrieval: `recall@k`/`precision@k` renamed **Evidence-Hit@k**.
# 9. Similarity threshold set on validation; cells that tuned it on the test set removed.
# 10. Model comparison redirected to validation.
# 11. Scope: **all AfrIFact languages** detected in the CSVs (no more hand-written list), with a count table per language and per split.
# 12. **External audit (V2.1)**: KB labels masked by default (header AND dedicated row) + ablation; anti-leakage check on evidence across all languages; similarity threshold chosen by human annotation (preregistered rule); Qwen 3.6 removed from the default comparison.
# 13. **V2.2 (executed-notebook audit)**: LLM restored after the comparison (the test had run on Gemini with an invalid key: 100% failures) + active-LLM check before the test; Gemini removed from the default comparison; `corpus_ouvert` mode (document passages without claims or labels, dev = train+val pool) alongside `memoire_fermee`; exact LLM-free retrieval diagnostic (Doc-Hit, MRR, random baseline, per-document CI); baseline and distinct-claim count displayed alongside the metrics.
# 14. Contradictory roadmap sections and historical "FIX …" sections removed from the notebook body.
# 15. **(2026-10-28, explicit request from the author)** The train/test split again becomes an EXTERNAL fact: two files already separated by document (`dataset_train_90.csv`, `dataset_test_final_10.csv`) replace both the three old raw files and the re-pooling/re-splitting done inside the notebook since 2026-10-20; the anti-leakage check (document + evidence) is kept, recomputed directly on these two files. NO trace of "validation" (file, variable, or alias) remains anywhere in the notebook. Consequence: Appendices C (reranker fine-tuning) and D (EASE augmentation), which only measured a "gain" by relying on this validation set, are removed from the executable body (23 cells) -- their content remains described as a future perspective (Appendix B).
# 
# 16. **(2026-11-02, explicit request from the author)** Merged into a single notebook: the 80/20 split (document-disjoint) and the NLLB-200 back-translation augmentation (budget raised from 20% to 30%, then to 100% on 2026-11-03), previously in a separate EDA notebook that was inconsistent with this one (which still loaded a frozen 90/10 split). The official result (`corpus_ouvert`) remains unchanged; the augmentation is added as an explicit ablation in `memoire_fermee` mode (section 10 bis), compared by per-document bootstrap against the non-augmented train set, never substituted for the official result.
# 
# 17. **(2026-11-04, explicit request from the author)** Groq and OpenRouter removed: the notebook is now **Gemini only** (`GOOGLE_API_KEY` the sole required secret). Removed the `FOURNISSEUR_LLM`/`_structured()` switch (a single provider, no more branching); removed the wait-time parsing specific to Groq's 429 error format (`_extraire_attente_suggeree`) and the branch handling the `tool_use_failed` bug (gpt-oss-120b/Groq), replaced by a generic exponential backoff + a fixed global safety pause in case of persistent rate-limiting (see section 17, `_evaluer_une_ligne`); `MODEL` now points directly to `gemini-2.5-flash-lite` (manual fallback: `MODELE_GEMINI_SECOURS`).
# 
# 18. **(2026-11-04, explicit request from the author -- card payment accepted)** Back to **OpenRouter only** (`OPENROUTER_API_KEY` the sole required secret, `GOOGLE_API_KEY`/Gemini removed after an episode of a few hours). `MODEL` switches back to `openai/gpt-oss-120b` (section 2). Restored `parallel_tool_calls=False` and `method="json_schema", strict=True` (supported by the OpenAI-compatible API, not by Gemini). Restored the dedicated branch for the `tool_use_failed`/`Tool call validation failed` bug (gpt-oss-120b/20b, see langchain-ai/langchain#34155) in `_invoquer_avec_tentatives_internes` and `_evaluer_une_ligne` (section 17) — relevant again since this exact model is active once more, potentially via an OpenRouter host subject to the same bug. The generic backoff (without precise delay parsing, introduced during the Gemini episode) is kept for rate-limiting/quota proper, since OpenRouter does not guarantee the same error-message format as the original direct Groq hosting.
# 
# ## Appendix B — Future perspectives
# FakeCovid ablation with near-duplicate control; MRR/nDCG with relevance judgments on the `corpus_ouvert` KB (currently computed only in `memoire_fermee` mode, via bge-m3 similarity above a threshold as a relevance proxy -- see section 11); human evaluation of translation.
# 
