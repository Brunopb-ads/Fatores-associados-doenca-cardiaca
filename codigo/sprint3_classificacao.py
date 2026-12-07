"""Sprint 3 - Classificação antes x depois do pré-processamento (validação da preparação dos dados).
Protocolo da Sprint 2: split 80/20 estratificado, random_state=42, One-Hot em Pipeline.
Script original produzido por integrante do grupo; adaptado apenas aos caminhos do repositório.
Uso (a partir da raiz do repositório): python codigo/sprint3_classificacao.py"""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay)

RAIZ = Path(__file__).resolve().parents[1]
RES, IMG = RAIZ / "resultados", RAIZ / "imagens"
BASES = {"Original": RAIZ / "dados" / "original" / "heart_disease_prediction_2026_original.csv",
         "Pré-processada": RAIZ / "dados" / "heart_disease_prediction_2026.csv"}
linhas, probs, preds, rf_imp = [], {}, {}, None
for nb, arq in BASES.items():
    df = pd.read_csv(arq); y = df.pop("heart_disease"); X = df
    cat = X.select_dtypes(exclude="number").columns.tolist(); num = [c for c in X.columns if c not in cat]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    modelos = {"Árvore de Decisão": (DecisionTreeClassifier(random_state=42), False),
               "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), False),
               "Regressão Logística": (LogisticRegression(max_iter=1000), True)}
    for nm, (m, esc) in modelos.items():
        prep = ColumnTransformer([("num", StandardScaler() if esc else "passthrough", num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        p = Pipeline([("prep", prep), ("m", m)]).fit(Xtr, ytr)
        pr = p.predict_proba(Xte)[:, 1]; pd_ = p.predict(Xte)
        linhas.append(dict(Base=nb, Modelo=nm, Acurácia=accuracy_score(yte, pd_), Precisão=precision_score(yte, pd_),
                           Recall=recall_score(yte, pd_), F1=f1_score(yte, pd_), AUC=roc_auc_score(yte, pr)))
        if nb == "Pré-processada":
            probs[nm] = (yte, pr); preds[nm] = (yte, pd_)
            if nm == "Random Forest":   # importância agregada por variável original
                nomes = p.named_steps["prep"].get_feature_names_out()
                imp = pd.Series(p.named_steps["m"].feature_importances_, index=nomes)
                agg = {}
                for k, v in imp.items():
                    k = k.split("__", 1)[1]
                    orig = next((c for c in cat if k.startswith(c + "_")), k)
                    agg[orig] = agg.get(orig, 0) + v
                rf_imp = pd.Series(agg).sort_values(ascending=False)

res = pd.DataFrame(linhas).round(4); res.to_csv(RES / "resultados_classificacao.csv", index=False); print(res.to_string(index=False))
rf_imp.round(4).to_csv(RES / "importancia_variaveis_rf.csv", header=["importancia"]); print(rf_imp.head(10).round(4))

# Fig 1 - comparação antes x depois
metricas = ["Acurácia", "F1", "AUC"]; modelos_n = res["Modelo"].unique()
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, met in zip(axs, metricas):
    w = .38; x = np.arange(len(modelos_n))
    a = res[res.Base == "Original"][met].values; b = res[res.Base == "Pré-processada"][met].values
    ax.bar(x - w/2, a, w, label="Original", color="#1f77b4"); ax.bar(x + w/2, b, w, label="Pré-processada", color="#ff7f0e")
    for xi, v in zip(x - w/2, a): ax.text(xi, v + .005, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x + w/2, b): ax.text(xi, v + .005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" ", "\n") for m in modelos_n], fontsize=8); ax.set_title(met); ax.set_ylim(.5, .92)
axs[0].legend(loc="upper left", fontsize=8); axs[0].set_ylabel("Valor da métrica")
fig.suptitle("Desempenho dos classificadores: base original x pré-processada"); plt.tight_layout()
plt.savefig(IMG / "fig1_comparacao_antes_depois.png", dpi=150); plt.close()

# Fig 2 - curvas ROC (base pré-processada)
plt.figure(figsize=(6, 5))
for nm, (yt, pr) in probs.items():
    f, t, _ = roc_curve(yt, pr); plt.plot(f, t, label=f"{nm} (AUC={roc_auc_score(yt, pr):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
plt.title("Curvas ROC - base pré-processada"); plt.legend(); plt.tight_layout()
plt.savefig(IMG / "fig2_curvas_roc.png", dpi=150); plt.close()

# Fig 3 - matrizes de confusão (base pré-processada)
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, (nm, (yt, pd_)) in zip(axs, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(yt, pd_), display_labels=["Sem doença", "Com doença"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(nm)
fig.suptitle("Matrizes de confusão - base pré-processada"); plt.tight_layout()
plt.savefig(IMG / "fig3_matrizes_confusao.png", dpi=150); plt.close()

# Fig 4 - importância (Random Forest)
rf_imp.head(10).sort_values().plot.barh(figsize=(7, 4.5), color="#1f77b4"); plt.xlabel("Importância relativa (Random Forest)")
plt.title("10 atributos mais importantes - base pré-processada"); plt.tight_layout()
plt.savefig(IMG / "fig4_importancia_variaveis.png", dpi=150); plt.close()


# =====================================================================
# PARTE 2 - Pergunta do projeto: sono e estresse ajudam a classificar a doença cardíaca?
# (base pré-processada; mesmo split e mesmo protocolo)
# =====================================================================
from scipy import stats
isc = lambda s: not pd.api.types.is_numeric_dtype(s)
df = pd.read_csv(BASES["Pré-processada"]); y = df.pop("heart_disease"); X = df
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Acurácia de referência (sempre prever 'sem doença'):", round(1 - yte.mean(), 4))

def roda(cols, tipo):
    c = [k for k in cols if isc(X[k])]; n = [k for k in cols if k not in c]
    prep = ColumnTransformer([("n", StandardScaler() if tipo == "lr" else "passthrough", n),
                              ("c", OneHotEncoder(handle_unknown="ignore"), c)])
    m = LogisticRegression(max_iter=1000) if tipo == "lr" else RandomForestClassifier(100, random_state=42, n_jobs=-1)
    p = Pipeline([("p", prep), ("m", m)]).fit(Xtr[cols], ytr); pr = p.predict_proba(Xte[cols])[:, 1]
    return dict(Acurácia=accuracy_score(yte, pr > .5), F1=f1_score(yte, pr > .5), AUC=roc_auc_score(yte, pr))

from sklearn.metrics import f1_score as f1_score  # (garante o import)
todos = list(X.columns); ss = ["sleep_hours", "stress_level"]; sem = [c for c in todos if c not in ss]
rows = []
for tipo, nome in [("lr", "Regressão Logística"), ("rf", "Random Forest")]:
    for cenario, cols in [("Somente sono + estresse", ss), ("Todos menos sono e estresse", sem), ("Todos os atributos", todos)]:
        rows.append(dict(Modelo=nome, Cenário=cenario, **roda(cols, tipo)))
ssres = pd.DataFrame(rows).round(4); ssres.to_csv(RES / "resultados_sono_estresse.csv", index=False); print(ssres.to_string(index=False))

# Fig 5 - AUC por cenário
fig, ax = plt.subplots(figsize=(8, 4.5)); w = .38
cen = ssres["Cenário"].unique(); x = np.arange(len(cen))
for i, (nome, cor) in enumerate([("Regressão Logística", "#1f77b4"), ("Random Forest", "#2ca02c")]):
    v = ssres[ssres.Modelo == nome]["AUC"].values
    ax.bar(x + (i - .5) * w, v, w, label=nome, color=cor)
    for xi, vi in zip(x + (i - .5) * w, v): ax.text(xi, vi + .005, f"{vi:.3f}", ha="center", fontsize=8)
ax.axhline(.5, color="gray", ls="--", lw=1); ax.text(2.45, .505, "acaso (0,5)", fontsize=8, color="gray", ha="right")
ax.set_xticks(x); ax.set_xticklabels([c.replace(" menos ", "\nmenos ").replace("Somente ", "Somente\n") for c in cen], fontsize=9)
ax.set_ylabel("AUC"); ax.set_ylim(.45, .92); ax.legend(); ax.set_title("Contribuição de sono e estresse para a classificação (AUC)")
plt.tight_layout(); plt.savefig(IMG / "fig5_sono_estresse_auc.png", dpi=150); plt.close()

# Odds ratios ajustados (por 1 DP) - regressão logística sem penalização, erro-padrão por Fisher
Z = pd.get_dummies(X, drop_first=True, dtype=float)
numc = [c for c in X.columns if not isc(X[c]) and X[c].nunique() > 2]
Z[numc] = (Z[numc] - Z[numc].mean()) / Z[numc].std()
def ajusta(Z):
    A = np.column_stack([np.ones(len(Z)), Z.values]); nomes = ["const"] + list(Z.columns)
    b = LogisticRegression(C=1e10, max_iter=3000, fit_intercept=False).fit(A, y).coef_[0]
    p = 1 / (1 + np.exp(-A @ b)); W = p * (1 - p); se = np.sqrt(np.diag(np.linalg.inv((A * W[:, None]).T @ A)))
    return pd.DataFrame({"b": b, "se": se}, index=nomes)
r = ajusta(Z); r["OR"] = np.exp(r.b); r["IC95_inf"] = np.exp(r.b - 1.96 * r.se); r["IC95_sup"] = np.exp(r.b + 1.96 * r.se)
r["p"] = 2 * (1 - stats.norm.cdf(abs(r.b / r.se)))
orr = r.drop("const")[["OR", "IC95_inf", "IC95_sup", "p"]].sort_values("OR"); orr.round(4).to_csv(RES / "odds_ratios.csv")
Z2 = Z.copy(); Z2["sono_x_estresse"] = Z2.sleep_hours * Z2.stress_level; r2 = ajusta(Z2)
print("Interação sono x estresse: p =", round(2 * (1 - stats.norm.cdf(abs(r2.loc["sono_x_estresse", "b"] / r2.loc["sono_x_estresse", "se"]))), 3))
print(orr.loc[["sleep_hours", "stress_level", "age", "hypertension"]].round(3))

# Fig 6 - odds ratios dos numéricos e binários principais
sel = ["age", "hypertension", "stress_level", "st_depression", "sleep_hours", "diabetes", "family_history", "bmi"]
o = orr.loc[[s for s in sel]].sort_values("OR")
plt.figure(figsize=(7, 4.5)); yy = np.arange(len(o))
plt.errorbar(o.OR, yy, xerr=[o.OR - o.IC95_inf, o.IC95_sup - o.OR], fmt="o", color="#1f77b4", capsize=3)
plt.axvline(1, color="gray", ls="--"); plt.yticks(yy, o.index); plt.xlabel("Odds ratio ajustado (por 1 DP, ou 1 vs 0) e IC 95%")
plt.title("Associação ajustada com doença cardíaca (Regressão Logística)"); plt.tight_layout()
plt.savefig(IMG / "fig6_odds_ratios.png", dpi=150); plt.close()
