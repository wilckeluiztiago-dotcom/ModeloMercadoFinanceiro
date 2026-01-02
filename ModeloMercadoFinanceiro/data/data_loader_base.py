# data/data_loader_base.py
# Autor: Luiz Tiago Wilcke
# Descrição: Classe base abstrata para carregadores de dados.
# Define a interface padrão que todos os processadores de dados (LOB, Macro, NLP) devem seguir.

from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, Dict

from utils.logger import logger
from config.config import ConfiguracaoGlobal

class CarregadorDadosBase(ABC):
    """
    Classe base para padronizar a ingestão de dados de diferentes fontes.
    Garante que todos os dados sejam carregados e validados de maneira consistente.
    """

    def __init__(self, caminho_arquivo: Optional[str] = None):
        """
        Inicializa o carregador de dados.
        
        Args:
            caminho_arquivo (str, opcional): Caminho absoluto para o arquivo de dados.
        """
        self.caminho_arquivo = caminho_arquivo
        self.dados_brutos = None
        self.dados_processados = None
        
        logger.info(f"Inicializando {self.__class__.__name__}...")

    @abstractmethod
    def carregar_dados(self) -> pd.DataFrame:
        """
        Método abstrato para carregar dados brutos da fonte (CSV, API, BD).
        Deve ser implementado pelas subclasses.
        """
        pass

    @abstractmethod
    def preprocessar(self) -> pd.DataFrame:
        """
        Método abstrato para limpar e formatar os dados carregados.
        Deve lidar com valores nulos, outliers e formatação de colunas.
        """
        pass

    def validar_dados(self, df: pd.DataFrame) -> bool:
        """
        Verificação básica de integridade dos dados.
        
        Args:
            df (pd.DataFrame): DataFrame a ser validado.
            
        Returns:
            bool: True se os dados forem válidos, False caso contrário.
        """
        if df is None or df.empty:
            logger.warning(f"[{self.__class__.__name__}] DataFrame está vazio ou é None.")
            return False
        
        # Verifica valores nulos
        nulos = df.isnull().sum().sum()
        if nulos > 0:
            logger.warning(f"[{self.__class__.__name__}] Encontrados {nulos} valores nulos nos dados.")
        
        logger.info(f"[{self.__class__.__name__}] Validação concluída. Shape: {df.shape}")
        return True

    def salvar_dados_processados(self, nome_arquivo: str):
        """
        Salva os dados processados em um arquivo CSV para cache/reuso.
        
        Args:
            nome_arquivo (str): Nome do arquivo de saída.
        """
        if self.dados_processados is None:
            logger.error("Sem dados processados para salvar.")
            return
        
        caminho_completo = os.path.join(ConfiguracaoGlobal.DIRETORIO_DADOS, nome_arquivo)
        try:
            self.dados_processados.to_csv(caminho_completo, index=False)
            logger.info(f"Dados processados salvos em: {caminho_completo}")
        except Exception as e:
            logger.error(f"Erro ao salvar dados processados: {e}")
