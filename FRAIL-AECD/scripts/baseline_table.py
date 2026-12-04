"""Tabela A3 (revisão): características na primeira avaliação de cada participante.
Uso (a partir de FRAIL-AECD/): python scripts/baseline_table.py  -> imprime e grava data/processed/tableA3_baseline.csv e .tex"""
import numpy as np, pandas as pd
d = pd.read_csv("data/interim/05. FRAIL_correct_dtypes.csv", low_memory=False)
b = d.sort_values(["ID_Aluno", "Momento"]).groupby("ID_Aluno", as_index=False).first()
N = len(b)
hg = [c for c in b.columns if c.startswith("HANDGRIP_") and "tent" in c]
b["Handgrip"] = b[hg].apply(pd.to_numeric, errors="coerce").max(axis=1)
b["BMI"] = b["ANTROPOMETRIA_Peso_Kg"] / (b["ANTROPOMETRIA_Estatura_cm"] / 100) ** 2
sarc = np.where(b["Handgrip"].isna(), np.nan, np.where(b["Genero"] == 1, b["Handgrip"] < 27, b["Handgrip"] < 16))
b["Sarc"] = sarc

rows = []
def cont(label, col, fmt="{:.1f}"):
    s = pd.to_numeric(b[col], errors="coerce").dropna()
    q1, q2, q3 = s.quantile([.25, .5, .75])
    rows.append((label, "", len(s), f"{fmt.format(q2)} [{fmt.format(q1)}--{fmt.format(q3)}]"))
def cat(label, series, levels):
    s = series.dropna(); first = True
    for lab, mask in levels:
        k = int(mask(s).sum())
        rows.append((label if first else "", lab, k, f"{100*k/len(s):.1f}\\%")); first = False
def section(t): rows.append((f"\\textit{{{t}}}", None, None, None))

section("Demographic and programme")
cont("Age (years)", "Age")
cat("Age group", b["Age"], [("$<$60", lambda s: s < 60), ("60--69", lambda s: (s >= 60) & (s < 70)),
                            ("70--79", lambda s: (s >= 70) & (s < 80)), ("$\\geq$80", lambda s: s >= 80)])
cat("Sex", b["Genero"], [("Female", lambda s: s == 0), ("Male", lambda s: s == 1)])
cont("Education (years)", "Escolaridade", "{:.0f}")
cat("Programme modality", b["Modalidade"], [("Aquatic", lambda s: s == 1), ("Aquatic + land", lambda s: s == 2), ("Land", lambda s: s == 0)])
cat("Weekly sessions", b["Freq_semanal"], [("$\\leq$2", lambda s: s <= 2), ("$>$2", lambda s: s > 2)])
section("Anthropometry")
cont("Height (cm)", "ANTROPOMETRIA_Estatura_cm")
cont("Weight (kg)", "ANTROPOMETRIA_Peso_Kg")
cont("BMI (kg/m$^2$)", "BMI")
cont("Fat mass (\\%)", "ANTROPOMETRIA_Massa_gorda")
cont("Lean mass (kg)", "ANTROPOMETRIA_Massa_magra_Kg")
cont("Visceral fat (level)", "ANTROPOMETRIA_Gordura_visceral")
section("Physical performance")
cont("Handgrip strength, best (kg)", "Handgrip")
cat("Probable sarcopenia$^{a}$", b["Sarc"], [("Yes", lambda s: s == 1)])
cont("TUG, simple (s)", "Best_TIMED_UP_AND_GO_Simples")
cont("TUG, dual task (s)", "Best_TIMED_UP_AND_GO_Dupla_tarefa")
cont("Sit-to-stand (repetitions)", "SIT_TO_STAND_Repetiçoes", "{:.0f}")
cont("6-minute walk distance (m)", "@6_MIN_ANDAR_Distancia_TOTAL_metros", "{:.0f}")
section("Cognition and self-reported health")
cont("MMSE total (0--30)", "MMSE_Total", "{:.0f}")
cont("EQ-5D VAS (0--100)", "EQ5D5L_A_sua_saude_hoje_0_100", "{:.0f}")
cat("EQ-5D mobility problems$^{b}$", b["EQ5D5L_MOBILIDADE"], [("Yes", lambda s: s > 1)])
section("Falls (previous 12 months)")
cat("At least one fall", b["Quedas_ultimos_12meses"], [("Yes", lambda s: s == 1)])
cat("Fear of falling", b["Quedas_12meses_Medo_cair_Sim_Não"], [("Yes", lambda s: s == 1)])

out = pd.DataFrame(rows, columns=["Variable", "Category", "n", "Statistic"])
out.to_csv("data/processed/tableA3_baseline.csv", index=False)
print("N participants:", N)
print(out.to_string(index=False))

L = [r"\begin{table}[H]", r"\color{blue}", r"\centering", r"\vskip -0.4cm",
     r"\caption{\textbb{Characteristics of the participants at their first assessment ($N=" + f"{N:,}" + r"$).}}",
     r"\vskip -0.2cm", r"\label{tab:cohort_characteristics}", r"\small", r"\begin{tabular}{llrl}", r"\toprule",
     r"\textbf{Variable} & \textbf{Category} & \textbf{$n$} & \textbf{Statistic} \\", r"\midrule"]
for v, c, n, s in rows:
    if c is None:
        if L[-1] != r"\midrule": L.append(r"\addlinespace")
        L.append(v + r" &&& \\")
    else:
        L.append(f"{v} & {c} & {n} & {s} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\begin{flushleft}", r"\footnotesize",
      r"One row per participant, using the first available assessment of each participant. Continuous variables are reported as median [interquartile range] and categorical variables as $n$ (\%) of valid responses; $n$ is the number of participants with an available value, which differs between variables because of missing data (e.g., weight and body composition are missing when the body-composition measurement was not performed or recorded, while height is recorded separately). Values are shown before imputation. TUG: Timed Up and Go; MMSE: Mini-Mental State Examination; VAS: visual analogue scale.",
      r"$^{a}$ Handgrip strength $<$27\,kg (men) or $<$16\,kg (women), EWGSOP2. $^{b}$ Any level above ``no problems''.",
      r"\end{flushleft}", r"\vskip -0.4cm", r"\end{table}"]
open("data/processed/tableA3_baseline.tex", "w", encoding="utf-8").write("\n".join(L) + "\n")
