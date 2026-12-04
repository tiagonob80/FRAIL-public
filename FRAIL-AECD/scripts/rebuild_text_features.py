"""
Revisão (Reviewer #3): reconstrói os inputs dos modelos (08/09) a partir do novo output do 07
(forward fill only, sem KNN), SEM voltar a correr o Universal Sentence Encoder (nb 08) nem o
Ollama/Qwen (nb 09).

Porque é equivalente: os embeddings (USE + TruncatedSVD) e os scores LLM dependem só do texto
livre de cada campo, e o texto não é afetado pela mudança de imputação (que é só numérica).
As features de texto são copiadas dos ficheiros antigos por (ID_Aluno, Momento). Para as poucas
linhas que não existem nos ficheiros antigos, usa-se um mapeamento texto -> features.

Uso (a partir de FRAIL-AECD/):  python scripts/rebuild_text_features.py
Gera:
  data/processed/08.FRAIL_with_tsvd_10dim_v2.csv
  data/processed/09.llm_v2.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW07 = ROOT / "data/interim/07. FRAIL_null_treatment.csv"
OLD08 = ROOT / "data/processed/08.FRAIL_with_tsvd_10dim.csv"
OLD09 = ROOT / "data/processed/09.llm.csv"
OUT08 = ROOT / "data/processed/08.FRAIL_with_tsvd_10dim_v2.csv"
OUT09 = ROOT / "data/processed/09.llm_v2.csv"

# campo de texto -> features derivadas
EMB = {
    "Quedas_12meses_Situacao":   [f"Q12M_Sit_Emb_{i}" for i in range(10)],
    "Quedas_12meses_Lesao_Tipo": [f"Q12M_LesTipo_Emb_{i}" for i in range(10)],
    "Quedas_12meses_Lesao_Local":[f"Q12M_LesLocal_Emb_{i}" for i in range(10)],
    "@6_MIN_ANDAR_Parou_Motivo": [f"6Min_ParouMot_Emb_{i}" for i in range(10)],
}
LLM = {
    "Quedas_12meses_Lesao_Tipo":  ["Quedas_12meses_Lesao_Gravidade"],
    "Quedas_12meses_Situacao":    ["Quedas_12meses_Situacao_score"],
    "@6_MIN_ANDAR_Parou_Motivo":  ["@6_MIN_ANDAR_Parou_Motivo_score"],
    "Quedas_12meses_Lesao_Local": ["Quedas_12meses_Lesao_Local_Gravidade"],
}


def norm(s):
    return s.fillna("").astype(str).str.strip()


def build(new07, old, mapping, out):
    df = new07.copy()
    unmapped = {}
    for text_col, feat_cols in mapping.items():
        key_old = norm(old[text_col])
        lut = old[feat_cols].groupby(key_old.values).first()
        # verificação: cada texto tem um único vetor
        n_var = old[feat_cols].round(6).groupby(key_old.values).nunique().max().max()
        if n_var > 1:
            print(f"  AVISO: '{text_col}' tem textos com mais de um vetor ({n_var})")
        key_new = norm(df[text_col])
        # 1) por chave (ID_Aluno, Momento): exatamente as features usadas antes
        by_key = (old.set_index(["ID_Aluno", "Momento"])[feat_cols]
                     .reindex(pd.MultiIndex.from_frame(df[["ID_Aluno", "Momento"]])))
        by_key.index = df.index
        # 2) fallback por texto para linhas novas
        by_txt = lut.reindex(key_new.values)
        by_txt.index = df.index
        has_key = np.repeat(by_key.notna().any(axis=1).values[:, None], len(feat_cols), axis=1)
        feats = by_key.where(has_key, by_txt)
        n_fallback = int(by_key.isna().all(axis=1).sum())
        print(f"  {text_col}: {n_fallback} linhas sem chave nos ficheiros antigos (fallback por texto)")
        miss = feats.isna().all(axis=1) & key_new.ne("")
        unmapped[text_col] = sorted(key_new[miss].unique().tolist())
        # texto vazio/sem mapeamento: usa o vetor da string vazia (como no nb 08)
        if "" in lut.index:
            feats.loc[feats.isna().all(axis=1)] = lut.loc[""].values
        df[feat_cols] = feats
    df.to_csv(out, index=False)
    print(f"-> {out.name}: {df.shape}")
    for k, v in unmapped.items():
        if v:
            print(f"  {k}: {len(v)} textos sem correspondência (ficam com o vetor de texto vazio): {v[:5]}")
    return df


if __name__ == "__main__":
    new07 = pd.read_csv(NEW07)
    old08 = pd.read_csv(OLD08)
    old09 = pd.read_csv(OLD09)
    print("novo 07:", new07.shape)
    build(new07, old08, EMB, OUT08)
    build(new07, old09, LLM, OUT09)
