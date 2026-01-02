# models/rl_agents/ppo_agent.py
# Autor: Luiz Tiago Wilcke
# Descrição: Agente PPO (Proximal Policy Optimization).
# Este é o agente principal que toma decisões de compra/venda baseado no estado de mercado.

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict

from models.rl_agents.rl_agent_base import AgenteRLBase
from models.rl_agents.actor_critic_network import RedeAtorCritico
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class AgentePPO(AgenteRLBase):
    """
    Melhora AgenteRLBase implementando o algoritmo PPO-Clip.
    Estável e eficiente para trading financeiro.
    """

    def __init__(self, observation_space, action_space):
        super().__init__(observation_space, action_space)
        
        # Hiperparâmetros
        self.gamma = ConfiguracaoGlobal.FATOR_DESCONTO_GAMMA
        self.eps_clip = ConfiguracaoGlobal.CLIP_EPSILON
        self.K_epochs = 4 # Quantas vezes reutilizar o lote para treino
        self.gae_lambda = ConfiguracaoGlobal.GAE_LAMBDA
        
        # Redes Neurais (Actor-Critic combinados ou separados)
        # Fix: Tratar dimensões se for tupla (ex: (60, 15)) para MLP flatten
        if isinstance(observation_space, tuple) or isinstance(observation_space, list):
            input_dim = 1
            for d in observation_space:
                input_dim *= d
            # Se for Transformer, a gente substitui depois, mas o init precisa passar
        else:
            input_dim = observation_space

        self.politica = RedeAtorCritico(input_dim, action_space).to(self.dispositivo)
        
        # Otimizador
        self.optimizer = optim.Adam([
            {'params': self.politica.actor.parameters(), 'lr': ConfiguracaoGlobal.TAXA_APRENDIZADO_ATOR},
            {'params': self.politica.critic.parameters(), 'lr': ConfiguracaoGlobal.TAXA_APRENDIZADO_CRITICO}
        ])
        
        # Buffer de memória para cálculo de GAE (Generalized Advantage Estimation)
        self.buffer_estados = []
        self.buffer_acoes = []
        self.buffer_logprobs = []
        self.buffer_recompensas = []
        self.buffer_is_terminals = []
        self.buffer_valores = [] # Guarda V(s) para cálculo de Vantagem

    def selecionar_acao(self, estado: np.ndarray, deterministico: bool = False):
        """
        Recebe estado (do feature aggregator), roda na rede e escolhe ação.
        """
        with torch.no_grad():
            estado_t = torch.FloatTensor(estado).to(self.dispositivo)
            # Se vier sem batch dimension, adiciona ([1, features])
            if estado_t.dim() == 1:
                estado_t = estado_t.unsqueeze(0)
            
            if deterministico:
                # Pega ação com maior probabilidade
                logits = self.politica.actor(estado_t)
                acao = torch.argmax(logits, dim=1)
                log_prob = None # Não precisamos de log_prob para inferência determinística
                valor = None
            else:
                # Amostra da distribuição
                acao, log_prob, _, valor = self.politica.obter_acao_e_valor(estado_t)
            
        return acao.item(), log_prob, valor

    def armazenar_transicao(self, estado, acao, log_prob, recompensa, done, valor):
        """Salva o step atual no buffer local."""
        self.buffer_estados.append(torch.FloatTensor(estado))
        self.buffer_acoes.append(torch.tensor(acao))
        self.buffer_logprobs.append(log_prob)
        self.buffer_recompensas.append(recompensa)
        self.buffer_is_terminals.append(done)
        self.buffer_valores.append(valor)

    def treinar(self):
        """
        Atualiza a política usando os dados acumulados no buffer.
        """
        # Converter listas para tensores
        # Nota: Idealmente faríamos processamento de lote mais robusto
        old_states = torch.stack(self.buffer_estados).to(self.dispositivo).detach()
        old_actions = torch.stack(self.buffer_acoes).to(self.dispositivo).detach()
        old_logprobs = torch.stack(self.buffer_logprobs).to(self.dispositivo).detach()
        old_values = torch.stack(self.buffer_valores).squeeze().to(self.dispositivo).detach()
        
        # Calcular Retornos e Vantagens (Monte Carlo com GAE seria melhor, aqui simplificado)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer_recompensas), reversed(self.buffer_is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        returns = torch.tensor(rewards, dtype=torch.float32).to(self.dispositivo)
        # Normalizar retornos
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)
        
        advantages = returns - old_values
        
        # Otimização por K épocas
        for _ in range(self.K_epochs):
            # Recalcula log_probs, state_values e dist_entropy para os estados antigos com a política NOVA
            _, logprobs, dist_entropy, state_values = self.politica.obter_acao_e_valor(old_states, old_actions)
            state_values = state_values.squeeze()
            
            # Razão de probabilidade (pi_theta / pi_theta_old)
            ratios = torch.exp(logprobs - old_logprobs)
            
            # PPO Loss function
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            loss_actor = -torch.min(surr1, surr2).mean()
            loss_critic = nn.MSELoss()(state_values, returns)
            
            loss = loss_actor + 0.5 * loss_critic - 0.01 * dist_entropy.mean()
            
            # Backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
        # Limpar buffer
        self.buffer_estados.clear()
        self.buffer_acoes.clear()
        self.buffer_logprobs.clear()
        self.buffer_recompensas.clear()
        self.buffer_is_terminals.clear()
        self.buffer_valores.clear()
        
        logger.info("Agente PPO atualizado com sucesso.")

    def salvar_modelo(self, nome: str = "ppo_model.pth"):
        super().salvar_objeto_checkpoint(self.politica.state_dict(), nome) # Ajustar chamada para utils se necessário

    def carregar_modelo(self, caminho: str):
        # Implementação de carregamento
        pass
