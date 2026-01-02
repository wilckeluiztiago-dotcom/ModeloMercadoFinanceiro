# models/rl_agents/rl_agent_base.py
# Autor: Luiz Tiago Wilcke
# Descrição: Classe Base Abstrata para Agentes de Reinforcement Learning.
# Define a interface comum que PPO e SAC devem implementar.

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Any

from config.config import ConfiguracaoGlobal
from utils.logger import logger

class AgenteRLBase(ABC):
    """
    Estrutura base para agentes de RL.
    Garante que métodos essenciais como 'selecionar_acao' e 'atualizar_politica' existam.
    """

    def __init__(self, observation_space, action_space):
        """
        Args:
            observation_space: Dimensão ou forma do espaço de observação.
            action_space: Dimensão do espaço de ação (número de ações discretas).
        """
        self.observation_space = observation_space
        self.action_space = action_space
        self.dispositivo = ConfiguracaoGlobal.DISPOSITIVO
        logger.info(f"Inicializando Agente Base: Obs={observation_space}, Actions={action_space}")

    @abstractmethod
    def selecionar_acao(self, estado: np.ndarray, deterministico: bool = False) -> np.ndarray:
        """
        Escolhe uma ação dado um estado.
        
        Args:
            estado (np.ndarray): O estado atual do ambiente.
            deterministico (bool): Se True, escolhe a melhor ação (greedy). Se False, usa amostragem estocástica.
            
        Returns:
            np.ndarray: A ação escolhida.
        """
        pass

    @abstractmethod
    def treinar(self, lotes_experiencia: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Atualiza os parâmetros do agente usando um lote de experiências (transições).
        
        Args:
            lotes_experiencia: Dicionário contendo 'states', 'actions', 'rewards', 'dones', etc.
            
        Returns:
            Dict: Métricas de treinamento (Losses, Entropia, etc).
        """
        pass

    @abstractmethod
    def salvar_modelo(self, caminho: str):
        """Salva os pesos do modelo."""
        pass

    @abstractmethod
    def carregar_modelo(self, caminho: str):
        """Carrega os pesos do modelo."""
        pass

    def preparar_tensor(self, dados: np.ndarray) -> torch.Tensor:
        """Utilitário para converter numpy para tensor no dispositivo correto."""
        return torch.as_tensor(dados, dtype=torch.float32).to(self.dispositivo)
