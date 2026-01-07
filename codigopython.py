import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 1. Carregamento e Limpeza dos Dados
# O arquivo deve estar na mesma pasta do script
file_name = 'ndt_tests_corrigido (1).csv'
df = pd.read_csv(file_name)

# Definição das colunas baseada no seu arquivo
tp_col = 'download_throughput_bps'
rtt_col = 'rtt_download_sec'
client_col = 'client'

# Remoção de valores nulos e garantia de throughput positivo para o modelo Gamma
df = df.dropna(subset=[tp_col, rtt_col])
df = df[df[tp_col] > 0]

# 2. Estimativa Global de Parâmetros (MLE) - Parte 1 do Projeto
# Parâmetro de forma (k) para a distribuição Gamma (Throughput)
params_gamma = stats.gamma.fit(df[tp_col], floc=0)
k_mle = params_gamma[0]

# Variância (sigma^2) para a distribuição Normal (RTT)
sigma2_mle = df[rtt_col].var()

print(f"--- Parâmetros Globais (MLE) ---")
print(f"k (Gamma Shape): {k_mle:.4f}")
print(f"sigma^2 (Normal Var): {sigma2_mle:.6f}\n")

# 3. Seleção de Clientes para Comparação (LRT) - Parte 2 do Projeto
# Selecionamos client01 e client10 conforme a análise prévia
id_a, id_b = 'client01', 'client10'

data_a = df[df[client_col] == id_a]
data_b = df[df[client_col] == id_b]

# Estatísticas do Throughput
y_a = data_a[tp_col].values
y_b = data_b[tp_col].values
n_a, n_b = len(y_a), len(y_b)
m_a, m_b = y_a.mean(), y_b.mean()
m_conj = (n_a * m_a + n_b * m_b) / (n_a + n_b)

# Estatísticas do RTT
r_a = data_a[rtt_col].values
r_b = data_b[rtt_col].values
mr_a, mr_b = r_a.mean(), r_b.mean()

# 4. Cálculo das Estatísticas de Teste (W_obs)
# LRT para Throughput (Modelo Gama-Gama) 
w_tp = 2 * k_mle * (n_a * np.log(m_conj / m_a) + n_b * np.log(m_conj / m_b))

# LRT para RTT (Modelo Normal-Normal) [cite: 236, 241]
w_rtt = (1 / sigma2_mle) * ((n_a * n_b) / (n_a + n_b)) * (mr_a - mr_b)**2

# Valor crítico Qui-quadrado (alpha=0.05, df=1) [cite: 218, 242]
chi2_crit = stats.chi2.ppf(0.95, df=1)

# 5. Impressão dos Resultados para o Relatório
print(f"--- Resultados do Teste de Hipótese (LRT) ---")
print(f"Valor Crítico (chi2, 1df): {chi2_crit:.4f}")
print(f"Throughput: W_obs = {w_tp:.4f} -> {'Rejeita H0' if w_tp > chi2_crit else 'Não Rejeita H0'}")
print(f"RTT: W_obs = {w_rtt:.4f} -> {'Rejeita H0' if w_rtt > chi2_crit else 'Não Rejeita H0'}\n")

# 6. Geração dos Gráficos (PNG) para o LaTeX
# Boxplot de Throughput
plt.figure(figsize=(8, 6))
plt.boxplot([y_a, y_b], labels=[id_a, id_b])
plt.title(f'Comparação de Throughput: {id_a} vs {id_b}')
plt.ylabel('Throughput (bps)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('boxplot_throughput.png')
plt.close()

# Boxplot de RTT
plt.figure(figsize=(8, 6))
plt.boxplot([r_a, r_b], labels=[id_a, id_b])
plt.title(f'Comparação de RTT: {id_a} vs {id_b}')
plt.ylabel('RTT (segundos)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('boxplot_rtt.png')
plt.close()

print("Gráficos 'boxplot_throughput.png' e 'boxplot_rtt.png' gerados com sucesso.")
