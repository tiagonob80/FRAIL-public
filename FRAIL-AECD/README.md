# FRAIL-AECD: analysis code

Code for the data preparation, modelling and evaluation in the FR(AI)L paper.

## Execution order

Run from the `notebooks/` folder, in this order:

| Step | What | Output |
|---|---|---|
| 1 | `02` to `05`: text cleaning, outliers, encoding, data types (`01` and `06` are exploratory) | `data/interim/05. FRAIL_correct_dtypes.csv` |
| 2 | `07. Missing Data Analysis and Treatment` | `data/interim/07. FRAIL_null_treatment.csv` |
| 3 | `08. Variable Encoding - string embeddings` (Universal Sentence Encoder + TruncatedSVD) and `09. LLM` (local LLM via Ollama) | `data/processed/08.FRAIL_with_tsvd_10dim.csv`, `data/processed/09.llm.csv` |
| 4 | `python scripts/rebuild_text_features.py` (from the `FRAIL-AECD/` folder) | `data/processed/08.FRAIL_with_tsvd_10dim_v2.csv`, `data/processed/09.llm_v2.csv` |
| 5 | `11a` (falls), `11b` (hospitalisation), `11c` (hospital assistance), `11d` (handgrip regression and sarcopenia) | `data/processed/table*_v2.csv`, `sarcopenia_catboost_v2.csv` |
| 6 | `11. Clustering`, `12` to `14` (descriptive analyses) | figures in the notebooks |

Step 4 combines the numeric variables from step 2 with the text-derived features from step 3 (embeddings and LLM scores), matched by `ID_Aluno` and `Momento`. The text features depend only on the free-text fields, so they do not need to be recomputed when the numeric preprocessing changes. Steps 3 and 4 only need to be rerun if the free-text fields change.

## Preprocessing and evaluation (revised version)

- **Within-participant filling (notebook 07):** forward fill only, so each assessment uses only that participant's earlier assessments. Backward fill is used only for time-invariant variables (date of birth, education).
- **Imputation and scaling:** KNN imputation (k = 10) and z-scoring are fitted on the training data only, inside each model pipeline (`scripts/frail_leakage_fix.py`). Outcome variables are never used for imputation.
- **Participant-level split:** each prediction task keeps one row per participant before the 80/20 stratified split, so no participant appears in both training and test sets.
- **Decision threshold:** chosen with out-of-fold predictions from 5-fold cross-validation inside the training set (F1 for falls and hospital outcomes, F2 for sarcopenia). The test set is used once.
- **No early stopping on the test set:** XGBoost and CatBoost use a fixed number of iterations; the MLP uses early stopping on a split of the training data.
- **10-fold cross-validation:** all preprocessing is fitted within each fold, with the same folds for every model.

The clustering analysis (notebook 11) is unsupervised and has no train/test split. It uses `data/interim/09. FRAIL_LLM.csv`, which was imputed on the full dataset (forward/backward fill and KNN).

## Optional: resumable runs

Set the environment variable `FRAIL_CACHE_DIR` to a folder to cache every model fit with joblib. A long run that is interrupted can then be resumed without refitting. Results are identical with or without the cache.
