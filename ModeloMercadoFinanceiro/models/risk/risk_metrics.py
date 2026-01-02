# models/risk/risk_metrics.py
# Autor: Luiz Tiago Wilcke
# Descrição: Calculadora de Métricas de Risco.
# Monitora o risco do portfólio em tempo real.

import numpy as np
from typing import List

class MetricasRisco:
    
    @staticmethod
    def calcular_var(retornos: List[float], confianca: float = 0.95) -> float:
        """
        Value at Risk (VaR) Histórico.
        A perda máxima esperada com X% de confiança.
        """
        if not retornos:
            return 0.0
        return np.percentile(retornos, (1 - confianca) * 100)

    @staticmethod
    def calcular_expected_shortfall(retornos: List[float], confianca: float = 0.95) -> float:
        """
        Expected Shortfall (CVaR).
        A perda média caso o VaR seja excedido (cauda longa).
        """
        if not retornos:
            return 0.0
        var = MetricasRisco.calcular_var(retornos, confianca)
        retornos_arr = np.array(retornos)
        perdas_cauda = retornos_arr[retornos_arr <= var]
        
        if len(perdas_cauda) == 0:
            return var
            
        return perdas_cauda.mean()

    @staticmethod
    def calcular_drawdown_maximo(valores: List[float]) -> float:
        """
        Max Drawdown (MDD). Maior queda percentual do pico ao vale.
        """
        if not valores:
            return 0.0
            
        arr = np.array(valores)
        pico_acumulado = np.maximum.accumulate(arr)
        drawdowns = (pico_acumulado - arr) / pico_acumulado
        return np.max(drawdowns)

