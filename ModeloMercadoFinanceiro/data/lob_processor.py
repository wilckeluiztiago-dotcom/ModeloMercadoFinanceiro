# data/lob_processor.py
# Autor: Luiz Tiago Wilcke
# Descrição: Módulo para processamento de dados de Limit Order Book (LOB).
# Calcula métricas de microestrutura de mercado como Order Imbalance, Spread e Liquidez.

import pandas as pd
import numpy as np
import os
from typing import List

from data.data_loader_base import CarregadorDadosBase
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class ProcessadorLOB(CarregadorDadosBase):
    """
    Processador especializado para dados de Book de Ofertas (L2Data).
    Calcula features avançadas usadas para prever movimentos de curto prazo.
    """

    def __init__(self, caminho_arquivo: str = ConfiguracaoGlobal.CAMINHO_DADOS_LOB):
        super().__init__(caminho_arquivo)
        self.niveis = ConfiguracaoGlobal.NIVEIS_LOB

    def carregar_dados(self) -> pd.DataFrame:
        """
        Carrega dados de LOB. Se o arquivo não existir, gera dados sintéticos 
        para fins de teste/prototipagem.
        """
        if os.path.exists(self.caminho_arquivo):
            try:
                self.dados_brutos = pd.read_csv(self.caminho_arquivo)
                logger.info(f"Dados LOB carregados de {self.caminho_arquivo}")
            except Exception as e:
                logger.error(f"Erro ao ler CSV LOB: {e}")
        else:
            logger.warning(f"Arquivo LOB {self.caminho_arquivo} não encontrado. Gerando dados sintéticos.")
            self.dados_brutos = self._gerar_dados_sinteticos()
            
        return self.dados_brutos

    def _gerar_dados_sinteticos(self, n_linhas: int = 5000) -> pd.DataFrame:
        """
        Gera um DataFrame de LOB sintético para simulação.
        Colunas: [bid_price_1, bid_size_1, ... bid_price_N, bid_size_N, ask_price_1, ...]
        """
        logger.info("Gerando dados LOB sintéticos...")
        dados = {
            'timestamp': pd.date_range(start='2024-01-01', periods=n_linhas, freq='1S')
        }
        
        preco_base = 100.0
        
        # Gera Bid/Ask para N níveis
        for i in range(1, self.niveis + 1):
            noise = np.random.normal(0, 0.1, n_linhas).cumsum()
            spread_level = i * 0.05
            
            # Preços
            dados[f'bid_price_{i}'] = preco_base + noise - spread_level - np.random.rand(n_linhas)*0.02
            dados[f'ask_price_{i}'] = preco_base + noise + spread_level + np.random.rand(n_linhas)*0.02
            
            # Volumes
            dados[f'bid_size_{i}'] = np.random.randint(1, 100, n_linhas)
            dados[f'ask_size_{i}'] = np.random.randint(1, 100, n_linhas)

        df = pd.DataFrame(dados)
        return df

    def preprocessar(self) -> pd.DataFrame:
        """
        Calcula indicadores de microestrutura a partir dos dados brutos de LOB.
        Features calculadas:
        - Mid Price
        - Spread (Bid-Ask)
        - Weighted Mid Price (WMP)
        - Order Book Imbalance (OBI)
        """
        if self.dados_brutos is None:
            self.carregar_dados()
            
        df = self.dados_brutos.copy()
        
        # 1. Mid Price (Nível 1)
        df['mid_price'] = (df['bid_price_1'] + df['ask_price_1']) / 2
        
        # 2. Spread (Nível 1)
        df['spread'] = df['ask_price_1'] - df['bid_price_1']
        
        # 3. Weighted Mid Price (WMP) - Considera volume
        # WMP = (Bid_Price * Ask_Size + Ask_Price * Bid_Size) / (Bid_Size + Ask_Size)
        df['wmp'] = (
            df['bid_price_1'] * df['ask_size_1'] + 
            df['ask_price_1'] * df['bid_size_1']
        ) / (df['bid_size_1'] + df['ask_size_1'])
        
        # 4. Order Book Imbalance (OBI)
        # OBI = (Bid_Size - Ask_Size) / (Bid_Size + Ask_Size)
        # Calcula para múltiplos níveis e tira uma média ou usa individualmente
        lista_obi = []
        for i in range(1, self.niveis + 1):
            obi_nivel = (
                df[f'bid_size_{i}'] - df[f'ask_size_{i}']
            ) / (df[f'bid_size_{i}'] + df[f'ask_size_{i}'] + 1e-8)
            df[f'obi_nivel_{i}'] = obi_nivel
            lista_obi.append(obi_nivel)
            
        # OBI Médio Global
        df['obi_global'] = pd.DataFrame(lista_obi).transpose().mean(axis=1)
        
        # 5. Profundidade de Mercado (Depth)
        # Soma total de volume nos bids vs asks
        colunas_bid_size = [c for c in df.columns if 'bid_size' in c]
        colunas_ask_size = [c for c in df.columns if 'ask_size' in c]
        
        df['total_bid_depth'] = df[colunas_bid_size].sum(axis=1)
        df['total_ask_depth'] = df[colunas_ask_size].sum(axis=1)
        
        # Remove colunas brutas se quisermos economizar memória, 
        # mas para o Transformer, quanto mais dados (se informativos), melhor.
        # Aqui vamos manter as features derivadas e as principais brutas.
        
        self.dados_processados = df.dropna()
        self.validar_dados(self.dados_processados)
        return self.dados_processados

if __name__ == "__main__":
    proc = ProcessadorLOB()
    df_lob = proc.preprocessar()
    print(df_lob[['mid_price', 'spread', 'obi_global']].head())
