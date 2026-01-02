# data/tech_indicators.py
# Autor: Luiz Tiago Wilcke
# Descrição: Gerador de Indicadores Técnicos avançados.
# Calcula métricas como RSI, MACD, Bandas de Bollinger e ATR para enriquecer o estado do agente.

import pandas as pd
import numpy as np

from utils.logger import logger

class GeradorIndicadoresTecnicos:
    """
    Classe utilitária para calcular indicadores técnicos a partir de dados OHLCV
    (Open, High, Low, Close, Volume).
    """

    @staticmethod
    def calcular_rsi(dados: pd.Series, janela: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI).
        Mede a velocidade e a mudança dos movimentos de preço.
        """
        delta = dados.diff()
        ganho = (delta.where(delta > 0, 0)).rolling(window=janela).mean()
        perda = (-delta.where(delta < 0, 0)).rolling(window=janela).mean()

        rs = ganho / (perda + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def calcular_macd(dados: pd.Series, curta: int = 12, longa: int = 26, sinal: int = 9) -> pd.DataFrame:
        """
        Moving Average Convergence Divergence (MACD).
        
        Returns:
            pd.DataFrame: Colunas ['macd_line', 'signal_line', 'macd_hist']
        """
        ema_curta = dados.ewm(span=curta, adjust=False).mean()
        ema_longa = dados.ewm(span=longa, adjust=False).mean()
        
        macd_line = ema_curta - ema_longa
        signal_line = macd_line.ewm(span=sinal, adjust=False).mean()
        macd_hist = macd_line - signal_line
        
        return pd.DataFrame({
            'macd_line': macd_line,
            'signal_line': signal_line,
            'macd_hist': macd_hist
        })

    @staticmethod
    def calcular_bollinger_bands(dados: pd.Series, janela: int = 20, desvios: int = 2) -> pd.DataFrame:
        """
        Bandas de Bollinger.
        Retorna banda superior, média móvel, e banda inferior.
        """
        sma = dados.rolling(window=janela).mean()
        std = dados.rolling(window=janela).std()
        
        upper = sma + (std * desvios)
        lower = sma - (std * desvios)
        
        return pd.DataFrame({
            'bb_upper': upper,
            'bb_mid': sma,
            'bb_lower': lower,
            'bb_width': (upper - lower) / sma  # Largura relativa da banda
        })

    @staticmethod
    def calcular_atr(high: pd.Series, low: pd.Series, close: pd.Series, janela: int = 14) -> pd.Series:
        """
        Average True Range (ATR).
        Mede a volatilidade do mercado.
        """
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=janela).mean()
        return atr
        
    @staticmethod
    def calcular_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        On-Balance Volume (OBV).
        Usa o fluxo de volume para prever mudanças no preço.
        """
        obv = [0]
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv.append(obv[-1] + volume.iloc[i])
            elif close.iloc[i] < close.iloc[i-1]:
                obv.append(obv[-1] - volume.iloc[i])
            else:
                obv.append(obv[-1])
        return pd.Series(obv, index=close.index)

    @classmethod
    def adicionar_todos_indicadores(cls, df: pd.DataFrame, coluna_preco: str = 'mid_price', coluna_volume: str = 'total_bid_depth') -> pd.DataFrame:
        """
        Pipeline principal que adiciona todos os indicadores implementados ao DataFrame.
        """
        if coluna_preco not in df.columns:
            logger.error(f"Coluna de preço '{coluna_preco}' não encontrada no DataFrame.")
            return df
            
        logger.info(f"Calculando indicadores técnicos na coluna: {coluna_preco}")
        
        # RSI
        df['rsi'] = cls.calcular_rsi(df[coluna_preco])
        
        # MACD
        macd_df = cls.calcular_macd(df[coluna_preco])
        df = pd.concat([df, macd_df], axis=1)
        
        # Bollinger Bands
        bb_df = cls.calcular_bollinger_bands(df[coluna_preco])
        df = pd.concat([df, bb_df], axis=1)
        
        # Médias Móveis Simples
        for janela in [20, 50, 200]:
            df[f'sma_{janela}'] = df[coluna_preco].rolling(window=janela).mean()
            
        return df.dropna()

if __name__ == "__main__":
    # Teste rápido
    precos = pd.Series(np.random.randn(100).cumsum() + 100)
    df_teste = pd.DataFrame({'mid_price': precos})
    
    gen = GeradorIndicadoresTecnicos()
    df_calc = gen.adicionar_todos_indicadores(df_teste)
    print(df_calc.tail())
