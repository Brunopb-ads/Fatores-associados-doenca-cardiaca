"""
Remoção de outliers (método IQR) - base heart_disease_prediction_2026
Entrada: dados/original/heart_disease_prediction_2026_original.csv | Saída: dados/heart_disease_prediction_2026.csv
Como usar (a partir da raiz do repositório):
    python codigo/tratar_outliers.py
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO_ENTRADA = RAIZ / "dados" / "original" / "heart_disease_prediction_2026_original.csv"
ARQUIVO_SAIDA = RAIZ / "dados" / "heart_disease_prediction_2026.csv"   # base final, usada na modelagem

# Colunas numéricas contínuas onde o IQR faz sentido.
# sleep_hours ficou de fora de propósito (faixa 4-10h é plausível e é variável-foco do projeto).
# Para incluir, basta adicionar "sleep_hours" na lista abaixo.
COLUNAS = ["bmi", "cholesterol", "max_heart_rate", "st_depression", "avg_resting_hr"]

df = pd.read_csv(ARQUIVO_ENTRADA)
print(f"Linhas originais: {len(df)}")

eh_outlier = pd.Series(False, index=df.index)
for col in COLUNAS:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    limite_inf, limite_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mascara = (df[col] < limite_inf) | (df[col] > limite_sup)
    eh_outlier |= mascara
    print(f"{col:15s} limites [{limite_inf:7.2f}, {limite_sup:7.2f}]  outliers: {mascara.sum()}")

df_limpo = df[~eh_outlier].reset_index(drop=True)
print(f"\nLinhas removidas: {eh_outlier.sum()} ({eh_outlier.mean()*100:.2f}%)")
print(f"Linhas finais: {len(df_limpo)}")
print(f"heart_disease antes: {df['heart_disease'].mean()*100:.1f}% | depois: {df_limpo['heart_disease'].mean()*100:.1f}%")

df_limpo.to_csv(ARQUIVO_SAIDA, index=False)

# Boxplots antes x depois
fig, eixos = plt.subplots(2, len(COLUNAS), figsize=(4 * len(COLUNAS), 7))
for i, col in enumerate(COLUNAS):
    eixos[0, i].boxplot(df[col]); eixos[0, i].set_title(f"{col}\n(antes)")
    eixos[1, i].boxplot(df_limpo[col]); eixos[1, i].set_title("(depois)")
plt.tight_layout()
plt.savefig(RAIZ / "imagens" / "boxplots_antes_depois.png", dpi=110)
print("Arquivos gerados:", ARQUIVO_SAIDA.name, "e imagens/boxplots_antes_depois.png")
