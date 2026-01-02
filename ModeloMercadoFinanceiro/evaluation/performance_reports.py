# evaluation/performance_reports.py
# Autor: Luiz Tiago Wilcke
# Descrição: Gerador de Relatórios Textuais e Métricas Consolidadas.

import numpy as np
import pandas as pd
import os
from config.config import ConfiguracaoGlobal
from utils.logger import logger
from models.risk.risk_metrics import MetricasRisco
from environment.reward_functions import CalculadoraRecompensa

class ReportGenerator:
    
    def __init__(self, historico_valores: list, historico_retornos: list):
        self.valores = historico_valores
        self.retornos = historico_retornos

    def gerar_relatorio_txt(self, nome_arquivo="relatorio_final.txt"):
        """Gera um resumo estatístico da performance."""
        logger.info("Calculando métricas finais...")
        
        retorno_total = (self.valores[-1] - self.valores[0]) / self.valores[0] * 100
        mdd = MetricasRisco.calcular_drawdown_maximo(self.valores) * 100
        sharpe = CalculadoraRecompensa.calcular_sharpe_ratio(self.retornos)
        volatilidade = np.std(self.retornos) * 100 # Volatilidade por step
        acima_da_agua = np.mean(np.array(self.retornos) > 0) * 100
        
        conteudo = f"""
============================================================
       RELATÓRIO DE PERFORMANCE - {ConfiguracaoGlobal.NOME_PROJETO}
============================================================
Autor: {ConfiguracaoGlobal.AUTOR}
Versão: {ConfiguracaoGlobal.VERSAO}
------------------------------------------------------------
MÉTRICAS PRINCIPAIS:

1. Retorno Total (ROI):      {retorno_total:.2f}%
2. Patrimônio Final:         ${self.valores[-1]:.2f}
3. Max Drawdown (MDD):       {mdd:.2f}%
4. Índice de Sharpe:         {sharpe:.4f}
5. Volatilidade (por step):  {volatilidade:.4f}%
6. Taxa de Win (Steps+):     {acima_da_agua:.2f}%

------------------------------------------------------------
ANÁLISE DE RISCO:
O modelo demonstrou capacidade de preservar capital? {'SIM' if mdd < 15 else 'ALERTA: Drawdown Alto'}
A consistência dos retornos é adequada? {'SIM' if sharpe > 1.0 else 'NÃO - Sharpe baixo'}
============================================================
        """
        
        caminho = os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, nome_arquivo)
        with open(caminho, 'w', encoding='utf-8') as f:
            f.write(conteudo)
            
        logger.info(f"Relatório TXT salvo em: {caminho}")
        # Também imprime no console
        print(conteudo)
