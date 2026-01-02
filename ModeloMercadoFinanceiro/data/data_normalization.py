# data/data_normalization.py
# Autor: Luiz Tiago Wilcke
# Descrição: Pipeline de Normalização de Dados.
# Garante que todas as features numéricas estejam na mesma escala antes de entrar na rede neural.

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Dict, List, Optional

from config.config import ConfiguracaoGlobal
from utils.logger import logger

class NormalizadorDados:
    """
    Gerenciador de normalização que mantém o estado dos scalers (médias, desvios, min, max)
    para garantir consistência entre Treino, Validação e Inferência em tempo real.
    """

    def __init__(self, metodo: str = ConfiguracaoGlobal.TIPO_NORMALIZACAO):
        """
        Args:
            metodo (str): 'min_max' ou 'z_score'.
        """
        self.metodo = metodo
        self.scaler = None
        self.colunas_ajustadas = []
        self.ajustado = False
        
        if self.metodo == 'min_max':
            self.scaler = MinMaxScaler(feature_range=(0, 1))
        elif self.metodo == 'z_score':
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Método de normalização desconhecido: {metodo}")
            
        logger.info(f"Normalizador inicializado com método: {self.metodo}")

    def ajustar(self, df: pd.DataFrame, colunas: List[str]):
        """
        Calcula os parâmetros de escala (fit) com base nos dados de treino.
        
        Args:
            df (pd.DataFrame): DataFrame de treino.
            colunas (List[str]): Lista de colunas numéricas a normalizar.
        """
        if not colunas:
            logger.warning("Lista de colunas vazia para ajustar.")
            return

        self.colunas_ajustadas = colunas
        dados_subset = df[self.colunas_ajustadas].values
        
        self.scaler.fit(dados_subset)
        self.ajustado = True
        logger.info(f"Normalizador ajustado em {len(colunas)} colunas.")

    def transformar(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica a transformação aos dados.
        
        Args:
            df (pd.DataFrame): Dados a transformar.
            
        Returns:
            pd.DataFrame: DataFrame com as colunas especificadas normalizadas.
        """
        if not self.ajustado:
            raise RuntimeError("Normalizador deve ser ajustado (fit) antes de transformar.")
            
        df_copia = df.copy()
        
        # Verifica se todas as colunas existem
        cols_missing = [c for c in self.colunas_ajustadas if c not in df_copia.columns]
        if cols_missing:
            raise ValueError(f"Colunas ausentes no DataFrame: {cols_missing}")
            
        dados_transformados = self.scaler.transform(df_copia[self.colunas_ajustadas].values)
        
        # Atualiza o DataFrame com valores normalizados
        df_copia[self.colunas_ajustadas] = dados_transformados
        
        return df_copia

    def transformar_inverso(self, dados: np.ndarray) -> np.ndarray:
        """
        Reverte a normalização (útil para plotar gráficos de preço real a partir da predição).
        """
        if not self.ajustado:
            raise RuntimeError("Normalizador não ajustado.")
            
        return self.scaler.inverse_transform(dados)

    def salvar_scaler(self, nome_arquivo: str = "scaler.joblib"):
        """
        Salva o objeto scaler em disco.
        """
        caminho = os.path.join(ConfiguracaoGlobal.DIRETORIO_MODELOS, nome_arquivo)
        joblib.dump({
            'scaler': self.scaler,
            'colunas': self.colunas_ajustadas,
            'metodo': self.metodo
        }, caminho)
        logger.info(f"Scaler salvo em {caminho}")

    def carregar_scaler(self, nome_arquivo: str = "scaler.joblib"):
        """
        Carrega um scaler pré-treinado.
        """
        caminho = os.path.join(ConfiguracaoGlobal.DIRETORIO_MODELOS, nome_arquivo)
        if os.path.exists(caminho):
            dados = joblib.load(caminho)
            self.scaler = dados['scaler']
            self.colunas_ajustadas = dados['colunas']
            self.metodo = dados['metodo']
            self.ajustado = True
            logger.info(f"Scaler carregado de {caminho}")
        else:
            logger.error(f"Arquivo scaler não encontrado: {caminho}")

if __name__ == "__main__":
    df = pd.DataFrame({
        'preco': [100, 101, 102, 99, 98],
        'volume': [1000, 1200, 1100, 900, 950]
    })
    
    norm = NormalizadorDados(metodo='min_max')
    norm.ajustar(df, ['preco', 'volume'])
    df_norm = norm.transform(df)
    
    print("Original:\n", df)
    print("Normalizado:\n", df_norm)
