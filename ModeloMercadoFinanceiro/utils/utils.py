# utils/utils.py
# Autor: Luiz Tiago Wilcke
# Descrição: Conjunto de funções utilitárias gerais para auxiliar no processamento de dados,
# cálculos matemáticos e manipulação de sistema.

import os
import random
import numpy as np
import torch
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Union, Tuple, Dict, Any

from config.config import ConfiguracaoGlobal
from utils.logger import logger

def definir_semente_reprodutibilidade(semente: int = ConfiguracaoGlobal.SEMENTE_ALEATORIA):
    """
    Define as sementes aleatórias para Python, NumPy e PyTorch para garantir
    que os resultados sejam reproduzíveis.
    
    Args:
        semente (int): O valor da semente a ser usado.
    """
    try:
        random.seed(semente)
        np.random.seed(semente)
        torch.manual_seed(semente)
        torch.cuda.manual_seed(semente)
        torch.cuda.manual_seed_all(semente) # Para multi-GPU
        
        # Configurações adicionais para determinismo no CuDNN
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        logger.info(f"Sementes de reprodutibilidade definidas para: {semente}")
    except Exception as e:
        logger.error(f"Erro ao definir sementes de reprodutibilidade: {e}")

def verificar_gpu_disponivel() -> bool:
    """
    Verifica se há uma GPU disponível para aceleração via CUDA.
    
    Returns:
        bool: True se GPU estiver disponível, False caso contrário.
    """
    disponivel = torch.cuda.is_available()
    if disponivel:
        nome_gpu = torch.cuda.get_device_name(0)
        logger.info(f"GPU detectada: {nome_gpu}")
    else:
        logger.warning("Nenhuma GPU detectada. Executando em CPU.")
    return disponivel

def criar_janelas_temporais(dados: np.ndarray, tamanho_janela: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforma uma série temporal em sequências de janelas deslizantes (features) 
    e alvos (targets) para treinamento supervisionado ou processamento sequencial.
    
    Args:
        dados (np.ndarray): Array de dados de entrada (série temporal).
        tamanho_janela (int): Tamanho da janela de lookback.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Tupla contendo X (janelas) e y (próximo valor).
    """
    X, y = [], []
    if len(dados) <= tamanho_janela:
        logger.error("Tamanho dos dados é menor que o tamanho da janela temporal.")
        return np.array(X), np.array(y)
        
    for i in range(len(dados) - tamanho_janela):
        X.append(dados[i:(i + tamanho_janela)])
        y.append(dados[i + tamanho_janela])
        
    return np.array(X), np.array(y)

def salvar_objeto_checkpoint(objeto: Any, nome_arquivo: str):
    """
    Salva um objeto genérico (modelo, dicionário, lista) em disco usando PyTorch save.
    
    Args:
        objeto (Any): O objeto a ser salvo.
        nome_arquivo (str): Nome do arquivo (incluindo extensão .pth ou .pt).
    """
    caminho_completo = os.path.join(ConfiguracaoGlobal.DIRETORIO_CHECKPOINTS, nome_arquivo)
    try:
        torch.save(objeto, caminho_completo)
        logger.info(f"Checkpoint salvo com sucesso em: {caminho_completo}")
    except Exception as e:
        logger.error(f"Falha ao salvar checkpoint {nome_arquivo}: {e}")

def carregar_objeto_checkpoint(nome_arquivo: str) -> Any:
    """
    Carrega um objeto salvo anteriormente do diretório de checkpoints.
    
    Args:
        nome_arquivo (str): Nome do arquivo para carregar.
        
    Returns:
        Any: O objeto carregado ou None se falhar.
    """
    caminho_completo = os.path.join(ConfiguracaoGlobal.DIRETORIO_CHECKPOINTS, nome_arquivo)
    if not os.path.exists(caminho_completo):
        logger.error(f"Arquivo de checkpoint não encontrado: {caminho_completo}")
        return None
        
    try:
        objeto = torch.load(caminho_completo, map_location=ConfiguracaoGlobal.DISPOSITIVO)
        logger.info(f"Checkpoint carregado de: {caminho_completo}")
        return objeto
    except Exception as e:
        logger.error(f"Falha ao carregar checkpoint {nome_arquivo}: {e}")
        return None

def calcular_retornos_logaritmicos(precos: pd.Series) -> pd.Series:
    """
    Calcula os retornos logarítmicos de uma série de preços.
    Retornos log são preferidos em modelos financeiros por suas propriedades estatísticas.
    
    Args:
        precos (pd.Series): Série pandas com preços de ativos.
        
    Returns:
        pd.Series: Série com retornos logarítmicos.
    """
    # Evita log de zero ou negativo adicionando um epsilon se necessário, 
    # mas idealmente preços são sempre positivos.
    return np.log(precos / precos.shift(1)).dropna()

def converter_para_tensor(dados: Union[np.ndarray, List], dispositivo: torch.device = None) -> torch.Tensor:
    """
    Converte dados (numpy ou lista) para Tensores PyTorch no dispositivo correto.
    
    Args:
        dados: Dados de entrada.
        dispositivo: Dispositivo alvo (CPU/GPU). Se None, usa o da config global.
        
    Returns:
        torch.Tensor: Tensor formatado.
    """
    if dispositivo is None:
        dispositivo = ConfiguracaoGlobal.DISPOSITIVO
        
    if not isinstance(dados, (np.ndarray, list)):
        # Tenta converter direto se não for lista/numpy, mas avisa
        try:
            return torch.tensor(dados, dtype=torch.float32).to(dispositivo)
        except Exception:
            logger.warning("Tipo de dado não suportado diretamente para conversão de tensor.")
            
    try:
        tensor = torch.tensor(dados, dtype=torch.float32).to(dispositivo)
        return tensor
    except Exception as e:
        logger.error(f"Erro na conversão para tensor: {e}")
        return torch.tensor([])

def formatar_tempo_decorrido(segundos: float) -> str:
    """
    Formata um intervalo de tempo em segundos para uma string legível (H:M:S).
    
    Args:
        segundos (float): Tempo em segundos.
        
    Returns:
        str: Tempo formatado.
    """
    return str(timedelta(seconds=int(segundos)))

# Teste simples se rodado diretamente
if __name__ == "__main__":
    logger.info("Testando módulo utils...")
    definir_semente_reprodutibilidade(123)
    verificar_gpu_disponivel()
    dados_teste = np.arange(10)
    X, y = criar_janelas_temporais(dados_teste, 3)
    print("Janelas (X):", X)
    print("Alvos (y):", y)
