"""Estatísticas descritivas e gráficos exploratórios da base sem outliers (para o relatório final).
Uso: python codigo/gerar_eda.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
df = pd.read_csv(RAIZ / "dados" / "heart_disease_prediction_2026.csv")
cat = df.select_dtypes(exclude="number").columns.tolist()
num = [c for c in df.columns if c not in cat]

d = df[num].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
d.round(2).to_csv(RAIZ / "resultados" / "eda_descritiva_numericas.csv")
linhas = []
for c in cat:
    vc = df[c].value_counts(normalize=True) * 100
    linhas.append({"variavel": c, "n_categorias": df[c].nunique(), "moda": vc.index[0],
                   "distribuicao": "; ".join(f"{k}: {v:.1f}%" for k, v in vc.items())})
pd.DataFrame(linhas).to_csv(RAIZ / "resultados" / "eda_descritiva_categoricas.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
s = pd.cut(df.sleep_hours, [0, 5, 6, 7, 8, 11], right=False, labels=["<5", "5–6", "6–7", "7–8", "8+"])
p = df.groupby(s, observed=True).heart_disease.mean() * 100
ax[0].bar(p.index.astype(str), p.values, color="#1f77b4"); ax[0].set_title("Prevalência por horas de sono"); ax[0].set_xlabel("Horas de sono"); ax[0].set_ylabel("% com doença cardíaca")
p = df.groupby("stress_level").heart_disease.mean() * 100
ax[1].plot(p.index, p.values, marker="o", color="#d62728"); ax[1].set_title("Prevalência por nível de estresse"); ax[1].set_xlabel("Nível de estresse (1–10)")
a = pd.cut(df.age, [0, 40, 60, 100], right=False, labels=["<40", "40–59", "60+"])
p = df.groupby(a, observed=True).heart_disease.mean() * 100
ax[2].bar(p.index.astype(str), p.values, color="#2ca02c"); ax[2].set_title("Prevalência por faixa etária"); ax[2].set_xlabel("Idade")
for x in ax: x.set_ylim(0, 85) if x is ax[2] else x.set_ylim(30, 60)
plt.suptitle("Prevalência de doença cardíaca na base sem outliers (n = %d)" % len(df)); plt.tight_layout()
plt.savefig(RAIZ / "imagens" / "eda_prevalencia.png", dpi=120)
print(d.round(2).to_string()); print(pd.DataFrame(linhas)[["variavel", "n_categorias", "moda"]].to_string())
print("prev sono:", (df.groupby(s, observed=True).heart_disease.mean()*100).round(1).to_dict())
print("prev estresse:", (df.groupby(pd.cut(df.stress_level,[0,3,6,10]),observed=True).heart_disease.mean()*100).round(1).to_dict())
print("duplicadas", df.duplicated().sum(), "ausentes", df.isna().sum().sum(), "positiva %", round(df.heart_disease.mean()*100,1))
