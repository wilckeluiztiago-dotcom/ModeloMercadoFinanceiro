# data/macro_data.py
# Autor: Luiz Tiago Wilcke
# Descrição: Carregador de Dados Macroeconômicos.
# Responsável por integrar indicadores econômicos globais (PIB, Juros, Inflação) ao modelo.

import pandas as pd
import numpy as np
import os
from typing import List, Optional

from data.data_loader_base import CarregadorDadosBase
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class MacroDataLoader(CarregadorDadosBase):
    """
    Carrega dados macroeconômicos de fontes como FRED (Federal Reserve Economic Data)
    ou arquivos CSV locais.
    """

    def __init__(self, caminho_arquivo: str = ConfiguracaoGlobal.CAMINHO_DADOS_MACRO):
        super().__init__(caminho_arquivo)
        self.indicadores = [
            'DGS10', # 10-Year Treasury Bond Yield
            'DGS2',  # 2-Year Treasury Bond Yield
            'UNRATE', # Unemployment Rate
            'CPIAUCSL', # Consumer Price Index (Inflation)
            'VIXCLS', # Volatility Index
            'USDBRL', # Taxa de Câmbio USD/BRL
            'CNYBRL', # Taxa de Câmbio CNY/BRL (Cruzado via USD)
            'RUBBRL'  # Taxa de Câmbio RUB/BRL (Cruzado via USD)
        ]

    def carregar_dados(self) -> pd.DataFrame:
        """
        Carrega dados macro. Tenta carregar de arquivo, senão gera sintético.
        """
        if os.path.exists(self.caminho_arquivo):
            try:
                self.dados_brutos = pd.read_csv(self.caminho_arquivo)
                self.dados_brutos['date'] = pd.to_datetime(self.dados_brutos['date'])
                self.dados_brutos.set_index('date', inplace=True)
                logger.info(f"Dados Macro carregados.")
            except Exception as e:
                logger.error(f"Erro ao carregar Macro Data: {e}")
        else:
            logger.warning("Dados Macro não encontrados. Gerando dados sintéticos aleatórios (Random Walk).")
            self.dados_brutos = self._gerar_macro_sintetico()
            
        return self.dados_brutos
        
    def _gerar_macro_sintetico(self, n_dias: int = 1000) -> pd.DataFrame:
        """
        Gera indicadores macroeconômicos simulados.
        """
        datas = pd.date_range(end='2024-01-01', periods=n_dias, freq='D')
        dados = {}
        
        # Geração de Random Walks
        dados['DGS10'] = 4.0 + np.cumsum(np.random.normal(0, 0.05, n_dias))
        dados['DGS2'] = 3.5 + np.cumsum(np.random.normal(0, 0.05, n_dias))
        dados['UNRATE'] = 3.5 + np.cumsum(np.random.normal(0, 0.02, n_dias))
        dados['CPIAUCSL'] = 100 + np.cumsum(np.random.normal(0.1, 0.2, n_dias)) # Inflação com tendência de alta
        dados['VIXCLS'] = 15 + np.random.normal(0, 2, n_dias) # Volatilidade mean-reverting
        
        # Geração de Moedas (Random Walk com drift e volatilidade específica)
        # USDBRL ~ 5.0
        dados['USDBRL'] = 5.0 + np.cumsum(np.random.normal(0, 0.03, n_dias))
        
        # CNYBRL ~ 0.70 (USDCNY ~ 7.1)
        # Gerando cruzado indireto para correlação realista
        dados['CNYBRL'] = dados['USDBRL'] * (1/7.1) + np.cumsum(np.random.normal(0, 0.005, n_dias))
        
        # RUBBRL ~ 0.055 (USDRUB ~ 90)
        dados['RUBBRL'] = dados['USDBRL'] * (1/90.0) + np.cumsum(np.random.normal(0, 0.001, n_dias))

        # Garante valores positivos onde faz sentido
        dados['UNRATE'] = np.maximum(dados['UNRATE'], 0)
        dados['VIXCLS'] = np.maximum(dados['VIXCLS'], 10)
        dados['USDBRL'] = np.maximum(dados['USDBRL'], 0.1)
        dados['CNYBRL'] = np.maximum(dados['CNYBRL'], 0.01)
        dados['RUBBRL'] = np.maximum(dados['RUBBRL'], 0.001)
        
        df = pd.DataFrame(dados, index=datas)
        return df

    def preprocessar(self) -> pd.DataFrame:
        """
        Calcula diferenciais (spreads) e variações percentuais.
        - Yield Curve Spread (10Y - 2Y)
        - Variação mensal da inflação
        """
        if self.dados_brutos is None:
            self.carregar_dados()
            
        df = self.dados_brutos.copy()
        
        # 1. Spread da Curva de Juros (Indicador de Recessão)
        if 'DGS10' in df.columns and 'DGS2' in df.columns:
            df['yield_spread_10y_2y'] = df['DGS10'] - df['DGS2']
            
        # 2. Currency Basket (Cesto de Moedas)
        # Definindo um índice equiponderado normalizado
        # Cada moeda contribui com 1/3 do valor do índice
        if all(x in df.columns for x in ['USDBRL', 'CNYBRL', 'RUBBRL']):
            # Normalização simples pelo valor inicial ou média para evitar que a moeda de maior valor domine
            # Aqui usaremos uma média ponderada pelos valores nominais atuais para simplificação e robustez
            # Mas para um "Basket" real, idealmente normalizamos para base 100.
            
            # Normalizando base 100 no início
            norm_usd = (df['USDBRL'] / df['USDBRL'].iloc[0]) * 100
            norm_cny = (df['CNYBRL'] / df['CNYBRL'].iloc[0]) * 100
            norm_rub = (df['RUBBRL'] / df['RUBBRL'].iloc[0]) * 100
            
            df['CURRENCY_BASKET'] = (norm_usd + norm_cny + norm_rub) / 3.0
            
        # 3. Variação Percentual (para torná-los estacionários)
        cols_para_diff = ['UNRATE', 'CPIAUCSL', 'USDBRL', 'CNYBRL', 'RUBBRL', 'CURRENCY_BASKET']
        for col in cols_para_diff:
            if col in df.columns:
                df[f'{col}_pct_change'] = df[col].pct_change()
                
        # Forward fill para preencher gaps (dados macro costumam ter gaps de fds ou mensal)
        df.fillna(method='ffill', inplace=True)
        df.dropna(inplace=True)
        
        self.dados_processados = df
        return self.dados_processados

if __name__ == "__main__":
    macro = MacroDataLoader()
    df_macro = macro.preprocessar()
    print(df_macro.tail())
