# models/rl_agents/replay_buffer.py
# Autor: Luiz Tiago Wilcke
# Descrição: Buffer de Replay para armazenar transições.
# Utilizado para armazenar 'rollouts' no PPO ou experiências passadas no SAC.

import torch
import numpy as np
from typing import Dict, List

from config.config import ConfiguracaoGlobal

class RolloutBufferPPO:
    """
    Armazena trajetórias completas para o PPO.
    Ao contrário do Replay Buffer tradicional (Off-Policy), o PPO limpa o buffer após cada atualização.
    """
    def __init__(self):
        self.estados = []
        self.acoes = []
        self.log_probs = []
        self.recompensas = []
        self.dones = []
        self.valores = [] # Valor estimado pelo Crítico
    
    def limpar(self):
        self.estados = []
        self.acoes = []
        self.log_probs = []
        self.recompensas = []
        self.dones = []
        self.valores = []

    def adicionar(self, estado, acao, log_prob, recompensa, done, valor):
        self.estados.append(estado)
        self.acoes.append(acao)
        self.log_probs.append(log_prob)
        self.recompensas.append(recompensa)
        self.dones.append(done)
        self.valores.append(valor)

    def obter_lote_treinamento(self, discount_gamma=0.99, gae_lambda=0.95):
        """
        Processa os dados para calcular Retornos e Vantagens (GAE).
        """
        # Converte listas para tensores
        # Assumindo que estado já é tensor ou numpy array.
        # Aqui simplificamos a lógica de conversão.
        pass # A lógica completa de GAE será implementada no Agente PPO para acesso direto ao valor do próximo estado. 
        
        # Este método retornará tensores prontos.
        return {
            'states': self.estados,
            'actions': self.acoes,
            # ...
        }

class ReplayBufferSimples:
    """
    Buffer circular padrão para algoritmos Off-Policy (DQN, SAC).
    """
    def __init__(self, capacidade_maxima: int, obs_dim: int, act_dim: int):
        self.capacidade = capacidade_maxima
        self.ptr = 0
        self.tamanho = 0
        
        self.estados = np.zeros((capacidade_maxima, obs_dim), dtype=np.float32)
        self.proximos_estados = np.zeros((capacidade_maxima, obs_dim), dtype=np.float32)
        self.acoes = np.zeros((capacidade_maxima, act_dim), dtype=np.float32)
        self.recompensas = np.zeros(capacidade_maxima, dtype=np.float32)
        self.dones = np.zeros(capacidade_maxima, dtype=np.float32)
        
    def adicionar(self, obs, next_obs, action, reward, done):
        self.estados[self.ptr] = obs
        self.proximos_estados[self.ptr] = next_obs
        self.acoes[self.ptr] = action
        self.recompensas[self.ptr] = reward
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacidade
        self.tamanho = min(self.tamanho + 1, self.capacidade)
        
    def amostrar(self, batch_size: int):
        indices = np.random.randint(0, self.tamanho, size=batch_size)
        return dict(
            estados=self.estados[indices],
            proximos_estados=self.proximos_estados[indices],
            acoes=self.acoes[indices],
            recompensas=self.recompensas[indices],
            dones=self.dones[indices]
        )
