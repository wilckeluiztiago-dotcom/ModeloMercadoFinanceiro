# environment/reward_functions.py
# Autor: Luiz Tiago Wilcke
# Descrição: Funções de Recompensa para o Agente.
# Não basta lucrar; é preciso lucrar com consistência e baixo risco.

import numpy as np
from typing import List

from config.config import ConfiguracaoGlobal
from utils.logger import logger

class CalculadoraRecompensa:
    """
    Biblioteca de funções de recompensa.
    Otimizar diretamente pnl (profit and loss) geralmente leva a comportamentos de alto risco.
    Otimizar Sharpe ou Sortino leva a comportamentos mais robustos.
    """

    @staticmethod
    def calcular_pnl_simples(valor_novo: float, valor_antigo: float) -> float:
        """
        Recompensa baseada puramente no lucro/prejuízo imediato.
        Vulnerável a alta volatilidade.
        """
        return valor_novo - valor_antigo

    @staticmethod
    def calcular_sharpe_ratio(retornos: List[float], risk_free_rate: float = 0.0) -> float:
        """
        Calcula o Índice de Sharpe de uma janela de retornos.
        Sharpe = (Media Retornos - Risk Free) / Desvio Padrão Retornos
        """
        if len(retornos) < 2:
            return 0.0
        
        arr_retornos = np.array(retornos)
        std = np.std(arr_retornos)
        
        if std == 0:
            return 0.0
            
        return (np.mean(arr_retornos) - risk_free_rate) / std

    @staticmethod
    def calcular_recompensa_sharpe_diferencial(retornos_historicos: List[float], retorno_novo: float, risk_free: float = 0.0, decay: float = 0.99) -> float:
        """
        Differential Sharpe Ratio (DSR).
        Ideal para aprendizado online (passo a passo), pois não requer uma janela fixa grande.
        Approxima o gradiente do Sharpe Ratio.
        """
        # Implementação simplificada para RL:
        # Aumentamos a recompensa se o novo retorno melhora o Sharpe acumulado.
        
        if len(retornos_historicos) < 10:
            return retorno_novo # Fallback para PnL no início
            
        sharpe_antigo = CalculadoraRecompensa.calcular_sharpe_ratio(retornos_historicos, risk_free)
        sharpe_novo = CalculadoraRecompensa.calcular_sharpe_ratio(retornos_historicos + [retorno_novo], risk_free)
        
        delta_sharpe = (sharpe_novo - sharpe_antigo) * 100 # Multiplicador para escala
        
        return delta_sharpe

    @staticmethod
    def calcular_penalidade_drawdown(valor_carteira_historico: List[float]) -> float:
        """
        Penaliza se o drawdown atual for grande.
        Drawdown = (Pico Maximo - Valor Atual) / Pico Maximo
        """
        if not valor_carteira_historico:
            return 0.0
            
        arr = np.array(valor_carteira_historico)
        pico = np.max(arr)
        valor_atual = arr[-1]
        
        drawdown = (pico - valor_atual) / pico
        
        # Penaliza quadraticamente drawdowns grandes
        return -(drawdown ** 2) * 100

    @staticmethod
    def recompensa_hibrida(retorno_passo: float, janela_retornos: List[float], janela_valores: List[float]) -> float:
        """
        Combina Vários fatores: Lucro - Risco - Custos.
        """
        # 1. Componente de Lucro (Log Return)
        comp_lucro = retorno_passo
        
        # 2. Componente de Volatilidade (Penalidade)
        if len(janela_retornos) > 5:
            volatilidade = np.std(janela_retornos[-10:])
            comp_risco = volatilidade * 0.1
        else:
            comp_risco = 0
            
        # 3. Componente de Drawdown
        dd_penalidade = 0
        if len(janela_valores) > 5:
            dd_penalidade = CalculadoraRecompensa.calcular_penalidade_drawdown(janela_valores) * 0.5
            
        recompensa_total = comp_lucro - comp_risco + dd_penalidade
        return recompensa_total
