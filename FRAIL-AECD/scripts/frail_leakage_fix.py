"""
FRAIL: leakage-free preprocessing, threshold selection and CV.
Drop-in helpers for notebooks 07 and 11a/11b/11c/11d (resposta ao Reviewer #3, ponto 1).

Uso típico em 11a:
    pipe  = make_pipeline_for(model, X, round_cols=BIN_ORD_COLS, scale=True)
    res   = holdout_eval(pipe, X_train, y_train, X_test, y_test, criterion="f1")
    aucs  = cv_auc(pipe, X, y)      # 10-fold, mesmos folds para todos os modelos
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import os

# Cache opcional dos treinos (export FRAIL_CACHE_DIR=...): permite retomar uma execução longa.
# Sem a variável definida, não muda nada.
_CACHE_DIR = os.environ.get("FRAIL_CACHE_DIR")


def _fit_predict(pipe, X_tr, y_tr, X_te):
    model = clone(pipe).fit(X_tr, y_tr)
    return model, model.predict_proba(X_te)[:, 1]


def _fit_predict_reg(pipe, X_tr, y_tr, X_te):
    model = clone(pipe).fit(X_tr, y_tr)
    return model, model.predict(X_te)


if _CACHE_DIR:
    from joblib import Memory
    _mem = Memory(_CACHE_DIR, verbose=0)
    fit_predict = _mem.cache(_fit_predict)
    fit_predict_reg = _mem.cache(_fit_predict_reg)
else:
    fit_predict = _fit_predict
    fit_predict_reg = _fit_predict_reg


# ---------------------------------------------------------------------------
# 1) Notebook 07: preenchimento longitudinal SÓ para a frente
#    Substitui: df.groupby("ID_Aluno")[col].transform(lambda x: x.ffill().bfill())
#    e REMOVE a célula do KNNImputer (passa para dentro do pipeline, abaixo).
# ---------------------------------------------------------------------------
# Variáveis que não mudam no tempo: aqui o bfill é defensável, mas tem de ser dito no texto.
STATIC_COLS = ["Data_nascimento", "Escolaridade", "MMSE_EDUCAÇAO"]


def within_subject_fill(df, time_varying_cols, static_cols=STATIC_COLS,
                        id_col="ID_Aluno", time_col="Momento"):
    """Forward fill por participante (usa só avaliações anteriores).
    Colunas estáticas (data de nascimento, escolaridade) podem usar ffill+bfill."""
    df = df.sort_values([id_col, time_col]).copy()   # ordem temporal garantida
    for c in time_varying_cols:
        if c in df.columns and c not in static_cols:
            df[c] = df.groupby(id_col)[c].ffill()
    for c in static_cols:
        if c in df.columns:
            df[c] = df.groupby(id_col)[c].transform(lambda s: s.ffill().bfill())
    return df


def recompute_age(df, birth_col="Data_nascimento", date_col="Data_avaliacao", age_col="Age"):
    """Idade em falta calculada a partir das datas (em vez de bfill)."""
    b = pd.to_datetime(df[birth_col], errors="coerce", dayfirst=True)
    d = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    est = np.floor((d - b).dt.days / 365.25)
    df[age_col] = df[age_col].fillna(est)
    return df


# ---------------------------------------------------------------------------
# 2) KNN imputation ajustada só no treino (dentro do pipeline)
#    Escala -> KNN(k=10) -> volta às unidades originais -> arredonda binárias/ordinais.
#    Só vê X (preditores), nunca y nem outras variáveis de outcome.
# ---------------------------------------------------------------------------
class KNNImputeRound(BaseEstimator, TransformerMixin):
    def __init__(self, n_neighbors=10, round_cols=()):
        self.n_neighbors = n_neighbors
        self.round_cols = round_cols

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.round_idx_ = [self.cols_.index(c) for c in self.round_cols if c in self.cols_]
        self.sc_ = StandardScaler().fit(X)                  # ignora NaN no fit
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit(self.sc_.transform(X))
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[self.cols_]
        Z = self.knn_.transform(self.sc_.transform(X))
        Xi = self.sc_.inverse_transform(Z)
        if self.round_idx_:
            Xi[:, self.round_idx_] = np.round(Xi[:, self.round_idx_])
        return Xi

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.cols_, dtype=object)


def make_preprocessor(num_cols, cat_cols, round_cols=(), scale=True):
    num_steps = [("knn", KNNImputeRound(n_neighbors=10, round_cols=round_cols))]
    if scale:  # z-score com média/desvio do treino (SVM, MLP, LogReg). Árvores não precisam.
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num_cols),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
          cat_cols)],
        remainder="drop", verbose_feature_names_out=False,
    )


def make_pipeline_for(model, X, round_cols=(), scale=True):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    pre = make_preprocessor(num_cols, cat_cols, round_cols=round_cols, scale=scale)
    pre.set_output(transform="pandas")   # mantém nomes das features (EBM, SHAP)
    return Pipeline([("pre", pre), ("clf", model)])


# ---------------------------------------------------------------------------
# 3) Threshold escolhido SÓ no treino, com predições out-of-fold (CV interna)
#    criterion: "f1" (o que o código fazia), "f2" (sarcopenia) ou "cost" (o que o texto diz)
# ---------------------------------------------------------------------------
def choose_threshold_oof(pipe, X_tr, y_tr, criterion="f1", c_fn=1.0, c_fp=1.0,
                         n_splits=5, seed=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_tr))
    for tr, va in cv.split(X_tr, y_tr):
        _, oof[va] = fit_predict(pipe, X_tr.iloc[tr], y_tr.iloc[tr], X_tr.iloc[va])
    y_tr = np.asarray(y_tr)

    if criterion in ("f1", "f2"):
        beta2 = 1.0 if criterion == "f1" else 4.0
        prec, rec, thr = precision_recall_curve(y_tr, oof)
        prec, rec = prec[:-1], rec[:-1]                 # alinhar com thr
        score = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-12)
        return float(thr[np.nanargmax(score)])

    if criterion == "cost":                             # minimiza c_fn*FN + c_fp*FP
        grid = np.linspace(0.01, 0.99, 99)
        costs = [c_fn * np.sum((oof < t) & (y_tr == 1)) + c_fp * np.sum((oof >= t) & (y_tr == 0))
                 for t in grid]
        return float(grid[int(np.argmin(costs))])

    raise ValueError("criterion must be 'f1', 'f2' or 'cost'")


def holdout_eval(pipe, X_tr, y_tr, X_te, y_te, criterion="f1", **kw):
    """Threshold fixado no treino -> modelo final no treino todo -> teste usado uma única vez."""
    thr = choose_threshold_oof(pipe, X_tr, y_tr, criterion=criterion, **kw)
    model, p = fit_predict(pipe, X_tr, y_tr, X_te)
    pred = (p >= thr).astype(int)
    return {
        "threshold": round(thr, 3),
        "AUROC": roc_auc_score(y_te, p),
        "PR-AUC": average_precision_score(y_te, p),
        "F1": f1_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "Precision": precision_score(y_te, pred, zero_division=0),
        "model": model,
        "proba": p,
    }


# ---------------------------------------------------------------------------
# 4) 10-fold CV para comparar modelos: pré-processamento ajustado em cada fold
#    (substitui preprocessor.fit_transform(X) antes do loop de CV)
#    Usar o mesmo seed para todos os modelos -> folds emparelhados para os testes.
#    Se algum dia houver >1 linha por participante: StratifiedGroupKFold(groups=ID_Aluno).
# ---------------------------------------------------------------------------
def cv_auc(pipe, X, y, n_splits=10, seed=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, va in cv.split(X, y):
        _, p = fit_predict(pipe, X.iloc[tr], y.iloc[tr], X.iloc[va])
        scores.append(roc_auc_score(y.iloc[va], p))
    return np.array(scores)


# ---------------------------------------------------------------------------
# 5) Regressão (handgrip): hold-out + 10-fold CV, pré-processamento dentro do pipeline
# ---------------------------------------------------------------------------
def regression_eval(pipe, X_tr, y_tr, X_te, y_te):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    model, pred = fit_predict_reg(pipe, X_tr, y_tr, X_te)
    return {"MAE": mean_absolute_error(y_te, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
            "R2": r2_score(y_te, pred), "model": model, "pred": pred}


def cv_mae(pipe, X, y, n_splits=10, seed=42):
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import KFold
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for tr, va in cv.split(X):
        _, p = fit_predict_reg(pipe, X.iloc[tr], y.iloc[tr], X.iloc[va])
        out.append(mean_absolute_error(y.iloc[va], p))
    return np.array(out)


if __name__ == "__main__":
    # smoke test com dados sintéticos
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "bin": rng.integers(0, 2, n).astype(float),
                      "cat": rng.choice(["x", "y"], n)})
    y = pd.Series((X["a"] + rng.normal(size=n) > 1).astype(int))
    X.loc[rng.random(n) < 0.2, "b"] = np.nan
    X.loc[rng.random(n) < 0.1, "bin"] = np.nan
    pipe = make_pipeline_for(LogisticRegression(max_iter=1000, class_weight="balanced"),
                             X, round_cols=["bin"])
    Xtr, Xte, ytr, yte = X.iloc[:480], X.iloc[480:], y.iloc[:480], y.iloc[480:]
    for crit in ("f1", "f2", "cost"):
        r = holdout_eval(pipe, Xtr, ytr, Xte, yte, criterion=crit, **({"c_fn": 5} if crit == "cost" else {}))
        print(crit, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "model"})
    print("CV AUC:", cv_auc(pipe, X, y).round(3))
