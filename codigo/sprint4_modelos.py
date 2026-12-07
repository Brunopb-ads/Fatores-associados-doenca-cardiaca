"""
Sprint 4 - Modelos treinados (ajuste de hiperparâmetros, avaliação e comparação)
Base: dados/heart_disease_prediction_2026.csv (96.847 registros, sem outliers pelo IQR)

Uso (a partir da raiz do repositório):
    python codigo/sprint4_modelos.py busca-dt-lr   # busca de hiperparâmetros: Árvore e Regressão Logística
    python codigo/sprint4_modelos.py busca-rf      # busca de hiperparâmetros: Random Forest (retoma se interrompida)
    python codigo/sprint4_modelos.py avaliacao     # treino final, teste, gráficos, IC bootstrap, McNemar e ablação
    python codigo/sprint4_modelos.py tudo          # executa as três etapas em sequência

Protocolo (igual ao da Sprint 3, para a comparação ser válida):
    divisão 80/20 estratificada, random_state=42. A busca usa SOMENTE o treino (validação cruzada de 3 folds);
    o conjunto de teste só é usado na avaliação final.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, ParameterSampler, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "dados" / "heart_disease_prediction_2026.csv"
RES = RAIZ / "resultados"
IMG = RAIZ / "imagens"
SEED = 42
NOMES = {"dt": "Árvore de Decisão", "rf": "Random Forest", "lr": "Regressão Logística"}
CV3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
SCORING = {"auc": "roc_auc", "f1": "f1", "acc": "accuracy"}


# ----------------------------------------------------------------------------- dados
def carregar():
    df = pd.read_csv(CSV)
    y = df["heart_disease"]
    X = df.drop(columns="heart_disease")
    cat = X.select_dtypes(exclude="number").columns.tolist()   # 8 atributos em texto
    num = [c for c in X.columns if c not in cat]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    return Xtr, Xte, ytr, yte, num, cat


def preprocessador(num, cat, escalar):
    """Imputação + (padronização só para Regressão Logística) + One-Hot. Ajustado apenas no treino (Pipeline)."""
    etapas_num = [("imp", SimpleImputer(strategy="median"))]
    if escalar:
        etapas_num.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("n", Pipeline(etapas_num), num),
        ("c", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def pipeline(chave, num, cat, **params):
    if chave == "dt":
        m = DecisionTreeClassifier(random_state=SEED, **params)
    elif chave == "rf":
        m = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    else:
        m = LogisticRegression(max_iter=2000, **params)
    return Pipeline([("p", preprocessador(num, cat, escalar=(chave == "lr"))), ("m", m)])


# ----------------------------------------------------------------------------- etapa 1/2: busca
def salvar_melhores(chave, params, auc, f1, acc):
    arq = RES / "sprint4_melhores_parametros.json"
    d = json.loads(arq.read_text()) if arq.exists() else {}
    d[chave] = {"parametros": params, "cv3_auc": round(auc, 4), "cv3_f1": round(f1, 4), "cv3_acc": round(acc, 4)}
    arq.write_text(json.dumps(d, indent=2, ensure_ascii=False))


def busca_dt_lr():
    Xtr, _, ytr, _, num, cat = carregar()
    grades = {
        "dt": {"m__max_depth": [4, 6, 8, 10, 12, 16, 20],
               "m__min_samples_leaf": [5, 20, 50, 100, 200]},
        "lr": {"m__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    }
    for chave, grade in grades.items():
        t = time.time()
        gs = GridSearchCV(pipeline(chave, num, cat), grade, cv=CV3, scoring=SCORING, refit="auc", n_jobs=1)
        gs.fit(Xtr, ytr)
        r = pd.DataFrame(gs.cv_results_)
        cols = [c for c in r.columns if c.startswith("param_")] + [
            "mean_test_auc", "std_test_auc", "mean_test_f1", "mean_test_acc", "rank_test_auc"]
        r[cols].sort_values("rank_test_auc").to_csv(RES / f"sprint4_busca_{chave}.csv", index=False)
        i = gs.best_index_
        melhores = {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v) for k, v in gs.best_params_.items()}
        salvar_melhores(chave, melhores, r.loc[i, "mean_test_auc"], r.loc[i, "mean_test_f1"], r.loc[i, "mean_test_acc"])
        print(f"{NOMES[chave]}: melhor {melhores} | AUC(cv3)={r.loc[i, 'mean_test_auc']:.4f} ({time.time()-t:.0f}s)")


def busca_rf(n_iter=10):
    Xtr, _, ytr, _, num, cat = carregar()
    espaco = {"max_depth": [8, 12, 16, 24, None],
              "min_samples_leaf": [1, 3, 5, 10, 20],
              "max_features": ["sqrt", "log2", 0.4]}
    candidatos = list(ParameterSampler(espaco, n_iter=n_iter, random_state=SEED))
    cache = RES / "sprint4_busca_rf_cache.json"
    feitos = json.loads(cache.read_text()) if cache.exists() else []
    chaves = {json.dumps(f["params"], sort_keys=True) for f in feitos}
    for p in candidatos:
        if json.dumps(p, sort_keys=True) in chaves:
            continue
        t = time.time()
        cv = cross_validate(pipeline("rf", num, cat, n_estimators=200, **p), Xtr, ytr,
                            cv=CV3, scoring=SCORING, n_jobs=1)
        feitos.append({"params": p, "auc": float(cv["test_auc"].mean()), "auc_std": float(cv["test_auc"].std()),
                       "f1": float(cv["test_f1"].mean()), "acc": float(cv["test_acc"].mean())})
        cache.write_text(json.dumps(feitos, indent=1))
        print(f"RF {p} -> AUC(cv3)={feitos[-1]['auc']:.4f} ({time.time()-t:.0f}s)", flush=True)
    if len(feitos) < len(candidatos):
        print(f"{len(feitos)}/{len(candidatos)} candidatos avaliados; rode de novo para continuar.")
        return
    linhas = [{**f["params"], "n_estimators": 200, "mean_test_auc": f["auc"], "std_test_auc": f["auc_std"],
               "mean_test_f1": f["f1"], "mean_test_acc": f["acc"]} for f in feitos]
    r = pd.DataFrame(linhas).sort_values("mean_test_auc", ascending=False)
    r.to_csv(RES / "sprint4_busca_rf.csv", index=False)
    melhor = max(feitos, key=lambda f: f["auc"])
    salvar_melhores("rf", {"n_estimators": 200, **melhor["params"]}, melhor["auc"], melhor["f1"], melhor["acc"])
    print("Melhor RF:", melhor["params"], f"AUC(cv3)={melhor['auc']:.4f}")


# ----------------------------------------------------------------------------- etapa 3: avaliação
def metricas(y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"Acurácia": accuracy_score(y, pred), "Precisão": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "AUC": roc_auc_score(y, proba),
            "VN": tn, "FP": fp, "FN": fn, "VP": tp}


def nomes_atributos(pipe, num, cat):
    """Importância por atributo ORIGINAL (soma das colunas One-Hot de cada categórica)."""
    nomes = pipe.named_steps["p"].get_feature_names_out()
    return nomes


def avaliacao():
    Xtr, Xte, ytr, yte, num, cat = carregar()
    melhores = json.loads((RES / "sprint4_melhores_parametros.json").read_text())
    base_params = {"dt": {}, "rf": {"n_estimators": 100}, "lr": {}}   # padrões usados na Sprint 3
    modelos, linhas, proba, pred = {}, [], {}, {}
    for chave in ["dt", "rf", "lr"]:
        for versao, params in [("Padrão (Sprint 3)", base_params[chave]), ("Otimizado", melhores[chave]["parametros"])]:
            t = time.time()
            p = pipeline(chave, num, cat, **params).fit(Xtr, ytr)
            pr, pb = p.predict(Xte), p.predict_proba(Xte)[:, 1]
            linhas.append({"Modelo": NOMES[chave], "Versão": versao, **metricas(yte, pr, pb)})
            if versao == "Otimizado":
                modelos[chave], proba[chave], pred[chave] = p, pb, pr
            print(f"{NOMES[chave]} - {versao}: acc={linhas[-1]['Acurácia']:.4f} auc={linhas[-1]['AUC']:.4f} ({time.time()-t:.0f}s)", flush=True)
    res = pd.DataFrame(linhas)
    res.round(4).to_csv(RES / "sprint4_metricas_teste.csv", index=False)
    pd.DataFrame({"y_real": yte.values, **{f"proba_{k}": v for k, v in proba.items()}}).round(5).to_csv(
        RES / "sprint4_predicoes_teste.csv", index=False)

    # --- IC 95% por bootstrap (reamostragem pareada do teste) e diferença de AUC
    rng = np.random.default_rng(SEED)
    y = yte.values
    n = len(y)
    B = 1000
    acc_b = {k: [] for k in modelos}
    auc_b = {k: [] for k in modelos}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k in modelos:
            acc_b[k].append(accuracy_score(y[i], pred[k][i]))
            auc_b[k].append(roc_auc_score(y[i], proba[k][i]))
    ic = []
    for k in modelos:
        ic.append({"Modelo": NOMES[k],
                   "Acurácia": np.mean(acc_b[k]), "Acurácia IC95 inf": np.percentile(acc_b[k], 2.5), "Acurácia IC95 sup": np.percentile(acc_b[k], 97.5),
                   "AUC": np.mean(auc_b[k]), "AUC IC95 inf": np.percentile(auc_b[k], 2.5), "AUC IC95 sup": np.percentile(auc_b[k], 97.5)})
    pd.DataFrame(ic).round(4).to_csv(RES / "sprint4_ic_bootstrap.csv", index=False)
    dif = []
    for a, b in [("lr", "rf"), ("lr", "dt"), ("rf", "dt")]:
        d = np.array(auc_b[a]) - np.array(auc_b[b])
        dif.append({"Comparação (AUC)": f"{NOMES[a]} − {NOMES[b]}", "Diferença média": d.mean(),
                    "IC95 inf": np.percentile(d, 2.5), "IC95 sup": np.percentile(d, 97.5)})
    pd.DataFrame(dif).round(4).to_csv(RES / "sprint4_diferenca_auc.csv", index=False)

    # --- McNemar exato (acertos/erros pareados)
    mc = []
    for a, b in [("lr", "rf"), ("lr", "dt"), ("rf", "dt")]:
        ca, cb = pred[a] == y, pred[b] == y
        so_a, so_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(so_a, so_a + so_b, 0.5).pvalue if (so_a + so_b) else 1.0
        mc.append({"Comparação": f"{NOMES[a]} × {NOMES[b]}", "Só o 1º acerta": so_a, "Só o 2º acerta": so_b, "p-valor": p})
    pd.DataFrame(mc).to_csv(RES / "sprint4_mcnemar.csv", index=False, float_format="%.3g")

    # --- Ablação com modelos otimizados (sono e estresse)
    cen = {"Somente sono + estresse": (["sleep_hours", "stress_level"], True),
           "Todos menos sono e estresse": (["sleep_hours", "stress_level"], False),
           "Todos os atributos": (None, None)}
    abl = []
    for chave in ["lr", "rf"]:
        for nome, (cols, manter) in cen.items():
            if cols is None:
                usar = list(Xtr.columns)
            else:
                usar = cols if manter else [c for c in Xtr.columns if c not in cols]
            n2 = [c for c in num if c in usar]
            c2 = [c for c in cat if c in usar]
            p = pipeline(chave, n2, c2, **melhores[chave]["parametros"]).fit(Xtr[usar], ytr)
            pb, pr = p.predict_proba(Xte[usar])[:, 1], p.predict(Xte[usar])
            abl.append({"Modelo": NOMES[chave], "Cenário": nome, "Acurácia": accuracy_score(yte, pr),
                        "F1": f1_score(yte, pr), "AUC": roc_auc_score(yte, pb)})
            print("ablação", chave, nome, round(abl[-1]["AUC"], 4), flush=True)
    pd.DataFrame(abl).round(4).to_csv(RES / "sprint4_ablacao_otimizados.csv", index=False)

    # --- Importâncias (RF otimizado) agregadas por atributo original
    rf = modelos["rf"]
    nomes = rf.named_steps["p"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["m"].feature_importances_, index=nomes)
    agreg = {}
    for nome, v in imp.items():
        base = nome.split("__", 1)[1]
        orig = next((c for c in cat if base.startswith(c + "_")), base)
        agreg[orig] = agreg.get(orig, 0) + v
    imp_a = pd.Series(agreg).sort_values(ascending=False)
    imp_a.round(4).rename("importancia").to_csv(RES / "sprint4_importancias_rf_otimizado.csv")

    # ------------------------------------------------------------------ figuras
    ordem = ["dt", "rf", "lr"]
    # Fig 7: padrão x otimizado
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a, met in zip(ax, ["Acurácia", "F1", "AUC"]):
        w = 0.38
        for j, ver in enumerate(["Padrão (Sprint 3)", "Otimizado"]):
            v = [res[(res.Modelo == NOMES[k]) & (res["Versão"] == ver)][met].iloc[0] for k in ordem]
            b = a.bar(np.arange(3) + (j - 0.5) * w, v, w, label=ver)
            for r_, x in zip(b, v):
                a.text(r_.get_x() + r_.get_width() / 2, x + 0.003, f"{x:.3f}", ha="center", fontsize=8)
        a.set_xticks(range(3)); a.set_xticklabels(["Árvore de\nDecisão", "Random\nForest", "Regressão\nLogística"])
        a.set_ylim(0.5, 0.92); a.set_title(met)
    ax[0].set_ylabel("Valor da métrica"); ax[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Desempenho no teste: hiperparâmetros padrão x otimizados (base sem outliers)")
    plt.tight_layout(); plt.savefig(IMG / "fig7_padrao_vs_otimizado.png", dpi=120); plt.close()
    # Fig 8: ROC
    plt.figure(figsize=(6.4, 5.2))
    for k in ordem:
        fpr, tpr, _ = roc_curve(yte, proba[k])
        plt.plot(fpr, tpr, label=f"{NOMES[k]} (AUC={roc_auc_score(yte, proba[k]):.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
    plt.title("Curvas ROC - modelos otimizados"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(IMG / "fig8_roc_otimizados.png", dpi=120); plt.close()
    # Fig 9: matrizes de confusão
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a, k in zip(ax, ordem):
        ConfusionMatrixDisplay(confusion_matrix(yte, pred[k]), display_labels=["Sem doença", "Com doença"]).plot(
            ax=a, cmap="Blues", colorbar=False, values_format="d")
        a.set_title(NOMES[k])
    fig.suptitle("Matrizes de confusão - modelos otimizados (teste)"); plt.tight_layout()
    plt.savefig(IMG / "fig9_matrizes_otimizados.png", dpi=120); plt.close()
    # Fig 10: importâncias RF otimizado
    plt.figure(figsize=(7, 5))
    imp_a.head(12)[::-1].plot.barh()
    plt.xlabel("Importância relativa (Random Forest otimizado)"); plt.title("12 atributos mais importantes")
    plt.tight_layout(); plt.savefig(IMG / "fig10_importancia_rf_otimizado.png", dpi=120); plt.close()
    # Fig 11: primeiros níveis da árvore otimizada
    arv = modelos["dt"]
    plt.figure(figsize=(16, 7))
    plot_tree(arv.named_steps["m"], max_depth=3, feature_names=[n.split("__", 1)[1] for n in arv.named_steps["p"].get_feature_names_out()],
              class_names=["Sem doença", "Com doença"], filled=True, impurity=False, proportion=True, fontsize=7)
    plt.title("Árvore de Decisão otimizada - 3 primeiros níveis"); plt.tight_layout()
    plt.savefig(IMG / "fig11_arvore_decisao.png", dpi=120); plt.close()
    print("Avaliação concluída.")


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if etapa in ("busca-dt-lr", "tudo"):
        busca_dt_lr()
    if etapa in ("busca-rf", "tudo"):
        busca_rf()
    if etapa in ("avaliacao", "tudo"):
        avaliacao()
