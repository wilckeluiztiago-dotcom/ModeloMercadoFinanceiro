# environment/market_env.py
# Autor: Luiz Tiago Wilcke
# Descrição: Ambiente de Mercado compatível com OpenAI Gym.
# Simula a execução de ordens usando dados históricos de LOB.

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict

from config.config import ConfiguracaoGlobal
from utils.logger import logger
from environment.reward_functions import CalculadoraRecompensa

class AmbienteMercadoFinanceiro(gym.Env):
    """
    Ambiente de simulação de trading.
    Ações: 0=COMPRAR, 1=VENDER, 2=MANTER
    Estado: [Janela de Preços/Indicadores]
    """
    
    metadata = {'render.modes': ['human']}

    def __init__(self, df_dados: pd.DataFrame, saldo_inicial: float = 10000.0):
        super(AmbienteMercadoFinanceiro, self).__init__()
        
        self.df = df_dados
        self.saldo_inicial = saldo_inicial
        
        # Ponteiros de tempo
        self.janela = ConfiguracaoGlobal.TAMANHO_JANELA_TEMPORAL
        self.step_atual = self.janela
        self.max_steps = len(self.df) - 1
        
        # Espaço de Ação: Discreto (Buy, Sell, Hold)
        self.action_space = spaces.Discrete(3)
        
        # Espaço de Observação: features do dataframe * janela
        n_features = self.df.shape[1]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.janela, n_features), 
            dtype=np.float32
        )
        
        # Estado do Portfolio
        self.saldo = saldo_inicial
        self.posicao_ativos = 0 # Quantidade de contratos/ações
        self.valor_carteira = saldo_inicial
        self.historico_valor = []
        self.historico_retornos = []
        
        logger.info(f"Ambiente de Mercado iniciado. Steps totais: {self.max_steps}")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.saldo = self.saldo_inicial
        self.posicao_ativos = 0
        self.valor_carteira = self.saldo_inicial
        self.historico_valor = [self.valor_carteira]
        self.historico_retornos = []
        
        # Começa em um ponto aleatório para variabilidade ou fixo no início da janela
        self.step_atual = self.janela
        
        obs = self._obter_observacao()
        info = self._obter_info()
        
        return obs, info

    def _obter_observacao(self):
        """
        Retorna a janela de dados [t - window : t]
        """
        # Pega as últimas 'janela' linhas até step_atual
        obs = self.df.iloc[self.step_atual - self.janela : self.step_atual].values
        return obs.astype(np.float32)

    def _obter_info(self):
        return {
            'saldo': self.saldo,
            'posicao': self.posicao_ativos,
            'valor_carteira': self.valor_carteira,
            'step': self.step_atual
        }

    def step(self, acao: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Executa um passo de simulação.
        """
        preco_atual = self.df.iloc[self.step_atual]['mid_price'] # Assume coluna 'mid_price'
        
        # Executar Ação
        self._executar_trade(acao, preco_atual)
        
        # Atualizar Ponteiro de Tempo
        self.step_atual += 1
        done = (self.step_atual >= self.max_steps)
        
        # Atualizar Valor da Carteira
        novo_valor_carteira = self.saldo + (self.posicao_ativos * preco_atual)
        retorno_step = (novo_valor_carteira - self.valor_carteira) / self.valor_carteira
        self.valor_carteira = novo_valor_carteira
        
        self.historico_valor.append(self.valor_carteira)
        self.historico_retornos.append(retorno_step)
        
        # Calcular Recompensa
        reward = CalculadoraRecompensa.recompensa_hibrida(
            retorno_step, 
            self.historico_retornos, 
            self.historico_valor
        )
        
        obs = self._obter_observacao()
        info = self._obter_info()
        
        # Se quebrar (saldo < 0), termina
        if self.valor_carteira <= 0:
            done = True
            reward = -100 # Penalidade forte
        
        return obs, reward, done, False, info

    def _executar_trade(self, acao, preco):
        """
        Lógica simples de execução.
        Ação 0: COMPRAR (1 unidade)
        Ação 1: VENDER (1 unidade)
        Ação 2: MANTER
        """
        custo = preco * ConfiguracaoGlobal.CUSTO_TRANSACAO
        
        if acao == 0: # Comprar
            custo_total = preco + custo
            if self.saldo >= custo_total:
                self.saldo -= custo_total
                self.posicao_ativos += 1
                
        elif acao == 1: # Vender
            if self.posicao_ativos > 0:
                receita = preco - custo
                self.saldo += receita
                self.posicao_ativos -= 1
        
        # Hold faz nada

    def render(self, mode='human'):
        print(f"Step: {self.step_atual} | Saldo: {self.saldo:.2f} | Pos: {self.posicao_ativos} | Valor: {self.valor_carteira:.2f}")

