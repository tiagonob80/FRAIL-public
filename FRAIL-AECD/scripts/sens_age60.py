"""Análise de sensibilidade (Reviewer, ponto 5): excluir participantes com <60 anos.
Uso (em notebooks/): python ../scripts/sens_age60.py [desc|falls|handgrip|clustering|clustering_random]"""
import json, io, contextlib, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
which = sys.argv[1]
OUT = "../data/processed"

def cells(nbf, idx, g=None, subs=()):
    nb = json.load(open(nbf, encoding="utf-8")); g = g if g is not None else {"display": lambda *a, **k: None}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in idx:
            s = "".join(nb["cells"][i]["source"])
            for a, b in subs: s = s.replace(a, b)
            exec(s, g); plt.close("all")
    return g

if which == "desc":
    d = pd.read_csv("../data/interim/05. FRAIL_correct_dtypes.csv", low_memory=False)
    base = d.sort_values(["ID_Aluno", "Momento"]).groupby("ID_Aluno").first()
    a = base["Age"]
    print("participantes:", len(base), "| idade na 1.a avaliação: media %.1f, min %d, max %d" % (a.mean(), a.min(), a.max()))
    for lo, hi in [(0, 50), (50, 55), (55, 60), (0, 60), (60, 65), (65, 200)]:
        m = (a >= lo) & (a < hi); print(f"  [{lo},{hi}): {m.sum()} ({m.mean()*100:.1f}%)")
    print("observações com idade <60:", (d["Age"] < 60).sum(), f"({(d['Age']<60).mean()*100:.1f}%)")
    y = base["Age"] < 60
    for c in ["Genero", "Quedas_ultimos_12meses"]:
        if c in base: print(c, "| <60:", round(base.loc[y, c].mean(), 3), "| >=60:", round(base.loc[~y, c].mean(), 3))

if which == "falls":
    g = cells("11a_Models_Quedas_Sim_Nao.ipynb", [1, 2, 3])
    X, y = g["X"], g["y"]
    print("modelação (quedas): n =", len(X), "| <60:", int((X["Age"] < 60).sum()), "| casos <60:",
          int(pd.to_numeric(pd.Series(y).replace({"Sim": 1, "Não": 0}), errors="coerce")[X["Age"] < 60].sum()))
    keep = X["Age"] >= 60
    g["X"], g["y"] = X[keep], pd.Series(y)[keep]
    g = cells("11a_Models_Quedas_Sim_Nao.ipynb", [7], g, subs=[('TABLE_NAME = "table3_falls_v2"', 'TABLE_NAME = "sens_age60_falls"')])
    print(g["table"][["AUROC", "PR-AUC", "F1", "Recall"]].to_string())
    print(g["cv_summary"].to_string())

if which == "handgrip":
    g = cells("11d_Models_HandGrip.ipynb", [1])
    n0 = len(g["df"]); g["df"] = g["df"][g["df"]["Age"] >= 60].reset_index(drop=True)
    print("handgrip: n =", n0, "-> >=60:", len(g["df"]))
    subs = [("table6_handgrip_v2", "sens_age60_handgrip"), ("handgrip_catboost_actual_vs_pred_v2", "sens_age60_hg_plot"),
            ("sarcopenia_catboost_v2", "sens_age60_sarcopenia"), ("sarcopenia_confusion_v2", "sens_age60_sarc_cm"),
            ("sarcopenia_shap_v2", "sens_age60_sarc_shap")]
    g = cells("11d_Models_HandGrip.ipynb", [2, 4, 5], g, subs=subs)
    print(g["table6"][["MAE", "RMSE", "R2", "CV10 MAE mean"]].to_string())
    print("sarcopenia:", {k: round(v, 3) for k, v in g["rs"].items()}, "| casos:", int(g["y_sarc"].sum()))

if which == "clustering":
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from scipy.optimize import linear_sum_assignment
    nb = json.load(open("11. Clustering.ipynb", encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    HEAD = ("import pandas as pd, numpy as np\nfrom sklearn.preprocessing import StandardScaler\n"
            "from sklearn.cluster import KMeans\nfrom sklearn.mixture import GaussianMixture\n"
            "from sklearn.metrics import silhouette_score\nrng = 42\n")

    def run_cfg(outcomes, model, k, min_age=None):
        g = {"display": lambda *a, **kw: None}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(HEAD + f"outcomes = {outcomes}\nmodel_choice = '{model}'\nk_choice = {k}\n", g)
            exec(src(5), g)
            if min_age is not None:
                keep = g["df"]["Age"] >= min_age
                g["df"] = g["df"][keep]; g["df_full"] = g["df_full"][keep]
            for i in (7, 10, 12, 14, 17, 20, 23):
                exec(src(i), g)
        return g

    rows = []
    for outcomes, model, k in [(False, "kmeans", 2), (False, "kmeans", 5), (True, "gmm", 2)]:
        gf = run_cfg(outcomes, model, k); gs = run_cfg(outcomes, model, k, min_age=60)
        lf, ls = gf["labels"], gs["labels"]
        common = ls.index
        ari = adjusted_rand_score(lf.loc[common], ls)
        # emparelhar clusters (maior sobreposição)
        ct = pd.crosstab(lf.loc[common], ls)
        r, c = linear_sum_assignment(-ct.values)
        mapping = {ct.columns[j]: ct.index[i] for i, j in zip(r, c)}
        ls_m = ls.map(mapping)
        agree = (lf.loc[common] == ls_m).mean()
        falls = gf["df_full"]["Quedas_ultimos_12meses"]
        fr_full = falls.groupby(lf).mean().round(3).to_dict()
        fr_sub = gs["df_full"]["Quedas_ultimos_12meses"].groupby(ls_m).mean().round(3).to_dict()
        sz_full = (lf.value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
        sz_sub = (ls_m.value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
        # perfis (médias no espaço do modelo completo, mesmas linhas)
        Xf = gf["X"]
        prof_f = Xf.groupby(lf).mean(); prof_s = Xf.loc[common].groupby(ls_m).mean()
        prof_corr = np.corrcoef(prof_f.loc[prof_s.index].values.ravel(), prof_s.values.ravel())[0, 1]
        sil_f = silhouette_score(gf["X"], lf); sil_s = silhouette_score(gs["X"], ls)
        rows.append(dict(config=f"{'outcome-aware' if outcomes else 'outcome-agnostic'} {model} k={k}",
                         n_full=len(lf), n_60=len(ls), ARI=round(ari, 3), same_cluster_pct=round(agree * 100, 1),
                         profile_corr=round(prof_corr, 3), sil_full=round(sil_f, 3), sil_60=round(sil_s, 3),
                         size_full=sz_full, size_60=sz_sub, falls_full=fr_full, falls_60=fr_sub))
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT}/sens_age60_clustering.csv", index=False)
    for r in rows: print(r)

if which == "clustering_random":
    # Controlo: remover ao acaso o mesmo nº de observações (3.3%) e ver quanto o clustering muda
    from sklearn.metrics import adjusted_rand_score
    nb = json.load(open("11. Clustering.ipynb", encoding="utf-8"))
    src = lambda i: "".join(nb["cells"][i]["source"])
    HEAD = ("import pandas as pd, numpy as np\nfrom sklearn.preprocessing import StandardScaler\n"
            "from sklearn.cluster import KMeans\nfrom sklearn.mixture import GaussianMixture\n"
            "from sklearn.metrics import silhouette_score\nrng = 42\n")
    def run_cfg(outcomes, model, k, drop_idx=None):
        g = {"display": lambda *a, **kw: None}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(HEAD + f"outcomes = {outcomes}\nmodel_choice = '{model}'\nk_choice = {k}\n", g)
            exec(src(5), g)
            if drop_idx is not None:
                g["df"] = g["df"].drop(index=drop_idx); g["df_full"] = g["df_full"].drop(index=drop_idx)
            for i in (7, 10, 12, 14, 17, 20, 23):
                exec(src(i), g)
        return g
    for outcomes, model, k in [(False, "kmeans", 2), (False, "kmeans", 5)]:
        gf = run_cfg(outcomes, model, k); lf = gf["labels"]
        n_drop = int((gf["df_full"]["Age"] < 60).sum())
        aris = []
        for s in range(5):
            idx = gf["df_full"].sample(n=n_drop, random_state=s).index
            gs = run_cfg(outcomes, model, k, drop_idx=idx); ls = gs["labels"]
            aris.append(adjusted_rand_score(lf.loc[ls.index], ls))
        print(f"{model} k={k}: remoção aleatória de {n_drop} obs -> ARI {np.round(aris, 3).tolist()} (média {np.mean(aris):.3f})")
