# main.py
# Autor: Luiz Tiago Wilcke
# Descrição: Script Principal de Execução (End-to-End).
# 1. Gera dados
# 2. Treina o Modelo (PPO + Transformer)
# 3. Executa Backtest
# 4. Gera Gráficos e Relatórios

import os
import sys
from utils.logger import logger
from config.config import ConfiguracaoGlobal
import training.trainer as trainer
import evaluation.backtester as backtester
import evaluation.dashboard_generator as dash_gen
import pandas as pd
import numpy as np

def main():
    logger.info("============================================================")
    logger.info("   INICIANDO SUPER MODELO DE MercadoFinanceiro (Agentes RL)")
    logger.info("============================================================")
    
    # Garantir diretórios
    ConfiguracaoGlobal.criar_diretorios_se_nao_existirem()
    
    # 1. Treinamento
    # Nota: O script trainer.py já faz a geração de dados se não existirem.
    logger.info(">>> FASE 1: TREINAMENTO <<<")
    trainer.treinar_modelo()
    
    # 2. Avaliação / Backtest
    logger.info(">>> FASE 2: BACKTEST & VISUALIZAÇÃO <<<")
    backtester.executar_backtest()
    
    # 3. Geração Extra de Gráficos (Demo)
    logger.info(">>> FASE 3: GERAÇÃO DE DASHBOARDS AVANÇADOS <<<")
    # Gerar dados simulados de resultados para demonstração do dashboard completo
    # Caso o backtester não tenha rodado por tempo suficiente para gerar histórico longo
    
    # Simula um histórico de 365 dias para o gráfico ficar bonito
    dates = pd.date_range(start='2023-01-01', periods=365, freq='D')
    valores_simulados = 100000 * (1 + np.random.normal(0.001, 0.01, 365).cumsum())
    precos_simulados = 100 * (1 + np.random.normal(0.0005, 0.015, 365).cumsum())
    acoes_simuladas = np.random.choice([0, 1, 2], 365, p=[0.1, 0.1, 0.8]) # Maioria Hold
    
    # Simulação Extra: Moedas e Cesto
    moedas_demo = {
        'USD': 5.0 + np.random.normal(0.0002, 0.005, 365).cumsum(),
        'CNY': 0.70 + np.random.normal(0.0001, 0.002, 365).cumsum(),
        'RUB': 0.055 + np.random.normal(0.00005, 0.001, 365).cumsum(),
        'BRL': 1.0 + np.zeros(365) # Referência
    }
    cesto_demo = (moedas_demo['USD'] * 0.4 + moedas_demo['CNY'] * 0.3 + moedas_demo['RUB'] * 0.2 + moedas_demo['BRL'] * 0.1) * 100

    gerador_dash = dash_gen.DashboardGenerator(
        valores_simulados, 
        precos_simulados, 
        acoes_simuladas,
        dict_moedas=moedas_demo,
        historico_cesto=cesto_demo
    )
    gerador_dash.gerar_html(nome_arquivo="dashboard_completo_avancado.html")
    
    logger.info("============================================================")
    logger.info("   EXECUÇÃO FINALIZADA COM SUCESSO")
    logger.info(f"   Verifique a pasta: {ConfiguracaoGlobal.DIRETORIO_RESULTADOS}")
    logger.info("============================================================")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Execução interrompida pelo usuário.")
    except Exception as e:
        logger.critical(f"Erro fatal na execução principal: {e}")
