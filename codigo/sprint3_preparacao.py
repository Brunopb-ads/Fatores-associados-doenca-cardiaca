"""Sprint 3 - Preparação dos dados: verificações e tabelas de apoio ao relatório.
Gera: resultados/sprint3_*.csv e imagens/fig_correlacoes.png
Uso (a partir da raiz do repositório): python codigo/sprint3_preparacao.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
orig = pd.read_csv(RAIZ / "dados" / "original" / "heart_disease_prediction_2026_original.csv")
final = pd.read_csv(RAIZ / "dados" / "heart_disease_prediction_2026.csv")
RES, IMG = RAIZ / "resultados", RAIZ / "imagens"

# 1) Qualidade: ausentes, duplicatas, tamanho, proporção do alvo
q = pd.DataFrame({
    "Base": ["Original", "Sem outliers (final)"],
    "Registros": [len(orig), len(final)], "Colunas": [orig.shape[1], final.shape[1]],
    "Valores ausentes": [int(orig.isna().sum().sum()), int(final.isna().sum().sum())],
    "Linhas duplicadas": [int(orig.duplicated().sum()), int(final.duplicated().sum())],
    "Classe positiva (%)": [round(orig.heart_disease.mean() * 100, 1), round(final.heart_disease.mean() * 100, 1)]})
q.to_csv(RES / "sprint3_qualidade.csv", index=False); print(q.to_string(index=False))

# 2) Variáveis tratadas: antes x depois
tratadas = ["bmi", "cholesterol", "max_heart_rate", "st_depression", "avg_resting_hr"]
linhas = []
for c in tratadas:
    linhas.append({"Variável": c, "Média antes": orig[c].mean(), "Média depois": final[c].mean(),
                   "Desvio antes": orig[c].std(), "Desvio depois": final[c].std(),
                   "Mín. antes": orig[c].min(), "Mín. depois": final[c].min(),
                   "Máx. antes": orig[c].max(), "Máx. depois": final[c].max()})
pd.DataFrame(linhas).round(2).to_csv(RES / "sprint3_antes_depois_variaveis.csv", index=False)

# 3) Seleção de atributos: correlações entre preditores e com o alvo (base final)
cat = final.select_dtypes(exclude="number").columns.tolist()
numericas = [c for c in final.columns if c not in cat]
corr = final[numericas].corr()
com_alvo = corr["heart_disease"].drop("heart_disease").sort_values(key=abs, ascending=False)
com_alvo.round(3).rename("correlacao_com_alvo").to_csv(RES / "sprint3_correlacao_alvo.csv")
pred = corr.drop(index="heart_disease", columns="heart_disease")
pares = pred.where(np.triu(np.ones(pred.shape), 1).astype(bool)).stack().rename("r").reset_index()
pares.columns = ["Atributo A", "Atributo B", "r"]
pares = pares.reindex(pares.r.abs().sort_values(ascending=False).index).head(8)
pares.round(3).to_csv(RES / "sprint3_pares_correlacionados.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
plt.colorbar(im, fraction=0.04); ax.set_title("Correlação de Pearson - variáveis numéricas e binárias (base final)")
plt.tight_layout(); plt.savefig(IMG / "fig_correlacoes.png", dpi=130); plt.close()
print("Correlação com o alvo:\n", com_alvo.round(3).to_string()); print("Pares mais correlacionados:\n", pares.round(3).to_string(index=False))

# 4) Conversão: categóricas e colunas geradas pelo One-Hot
conv = pd.DataFrame({"Variável": cat, "Categorias": [final[c].nunique() for c in cat],
                     "Valores": [", ".join(sorted(final[c].unique())) for c in cat]})
conv.to_csv(RES / "sprint3_conversao_categoricas.csv", index=False)
n_num = len([c for c in final.columns if c not in cat and c != "heart_disease"])
n_oh = int(conv.Categorias.sum())
print(conv.to_string(index=False)); print("atributos numéricos/binários:", n_num, "| colunas One-Hot:", n_oh, "| total para os modelos:", n_num + n_oh)
