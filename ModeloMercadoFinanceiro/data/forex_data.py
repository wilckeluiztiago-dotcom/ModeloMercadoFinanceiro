# data/forex_data.py
# Autor: Luiz Tiago Wilcke
# Descrição: Carregador de Dados de Moedas (Forex).
# Responsável por integrar dados de USD, CNY, RUB, BRL e Cesta de Moedas.

import pandas as pd
import numpy as np
import os
from typing import List, Optional

from data.data_loader_base import CarregadorDadosBase
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class ForexDataLoader(CarregadorDadosBase):
    """
    Carrega dados de câmbio (Forex) de fontes externas ou gera dados sintéticos.
    Moedas suportadas: USD, CNY, RUB, BRL (implícito no par), Basket.
    """

    def __init__(self, caminho_arquivo: str = os.path.join(ConfiguracaoGlobal.DIRETORIO_DADOS, "forex_data.csv")):
        super().__init__(caminho_arquivo)
        self.pares_moedas = [
            'USDBRL', # Dólar Americano
            'CNYBRL', # Yuan Chinês
            'RUBBRL', # Rublo Russo
            'BASKET'  # Cesta de Moedas
        ]

    def carregar_dados(self) -> pd.DataFrame:
        """
        Carrega dados Forex. Tenta carregar de arquivo, senão gera sintético.
        """
        if os.path.exists(self.caminho_arquivo):
            try:
                self.dados_brutos = pd.read_csv(self.caminho_arquivo)
                if 'date' in self.dados_brutos.columns:
                    self.dados_brutos['date'] = pd.to_datetime(self.dados_brutos['date'])
                    self.dados_brutos.set_index('date', inplace=True)
                logger.info(f"Dados Forex carregados de {self.caminho_arquivo}.")
            except Exception as e:
                logger.error(f"Erro ao carregar Forex Data: {e}")
                self.dados_brutos = self._gerar_forex_sintetico()
        else:
            logger.warning("Dados Forex não encontrados. Gerando dados sintéticos (Random Walk Correlacionado).")
            self.dados_brutos = self._gerar_forex_sintetico()
            
        return self.dados_brutos
        
    def _gerar_forex_sintetico(self, n_dias: int = 1000) -> pd.DataFrame:
        """
        Gera dados de câmbio simulados com alguma correlação.
        """
        # Data final alinhada com macro_data se possível, mas aqui fixamos para garantir execução
        datas = pd.date_range(end='2024-01-01', periods=n_dias, freq='D')
        dados = {}
        
        # Parâmetros base (Valores aproximados em Reais)
        precos_iniciais = {
            'USDBRL': 5.00,
            'CNYBRL': 0.70,
            'RUBBRL': 0.055
        }
        
        # Gerar Random Walks
        for par, preco_init in precos_iniciais.items():
            # Volatilidade diária ~1%
            returns = np.random.normal(0, 0.01, n_dias)
            caminho_precos = preco_init * (1 + np.cumsum(returns))
            # Garantir não negativo
            dados[par] = np.maximum(caminho_precos, 0.0001)
            
        # Calcular Basket (Exemplo: Média ponderada ou Índice DXY simulado)
        # Aqui, uma cesta simples equiponderada normalizada
        dados['BASKET'] = (dados['USDBRL'] + dados['CNYBRL']*7 + dados['RUBBRL']*90) / 3
        
        df = pd.DataFrame(dados, index=datas)
        return df

    def preprocessar(self) -> pd.DataFrame:
        """
        Calcula retornos e volatilidade das moedas.
        """
        if self.dados_brutos is None:
            self.carregar_dados()
            
        df = self.dados_brutos.copy()
        
        # Calcular Retornos Logarítmicos e Volatilidade Móvel
        for col in self.pares_moedas:
            if col in df.columns:
                df[f'{col}_log_ret'] = np.log(df[col] / df[col].shift(1))
                df[f'{col}_vol_20d'] = df[f'{col}_log_ret'].rolling(window=20).std()
                
        # Forward fill e limpeza
        df.fillna(method='ffill', inplace=True)
        df.dropna(inplace=True)
        
        self.dados_processados = df
        return self.dados_processados

if __name__ == "__main__":
    forex = ForexDataLoader()
    df_forex = forex.preprocessar()
    print(df_forex.tail())
