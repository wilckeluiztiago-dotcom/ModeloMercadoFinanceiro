import numpy as np
import pandas as pd
import evaluation.dashboard_generator as dash_gen
from config.config import ConfiguracaoGlobal

# Ensure directories exist
ConfiguracaoGlobal.criar_diretorios_se_nao_existirem()

print("Gerando dados simulados...")
# Simula um histórico de 365 dias
dates = pd.date_range(start='2023-01-01', periods=365, freq='D')
valores_simulados = 100000 * (1 + np.random.normal(0.001, 0.01, 365).cumsum())
precos_simulados = 100 * (1 + np.random.normal(0.0005, 0.015, 365).cumsum())
acoes_simuladas = np.random.choice([0, 1, 2], 365, p=[0.1, 0.1, 0.8]) 

# Simulação Extra: Moedas e Cesto
moedas_demo = {
    'USD': 5.0 + np.random.normal(0.0002, 0.005, 365).cumsum(),
    'CNY': 0.70 + np.random.normal(0.0001, 0.002, 365).cumsum(),
    'RUB': 0.055 + np.random.normal(0.00005, 0.001, 365).cumsum(),
    'BRL': 1.0 + np.zeros(365) # Referência
}
cesto_demo = (moedas_demo['USD'] * 0.4 + moedas_demo['CNY'] * 0.3 + moedas_demo['RUB'] * 0.2 + moedas_demo['BRL'] * 0.1) * 100

print("Instanciando DashboardGenerator...")
gerador_dash = dash_gen.DashboardGenerator(
    valores_simulados, 
    precos_simulados, 
    acoes_simuladas,
    dict_moedas=moedas_demo,
    historico_cesto=cesto_demo
)

print("Gerando HTML...")
gerador_dash.gerar_html(nome_arquivo="dashboard_verificacao_rapida.html")
print("Concluído.")
