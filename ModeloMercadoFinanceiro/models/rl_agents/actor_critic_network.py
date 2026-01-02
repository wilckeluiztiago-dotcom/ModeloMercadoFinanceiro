# models/rl_agents/actor_critic_network.py
# Autor: Luiz Tiago Wilcke
# Descrição: Redes Neurais para Actor (Política) e Critic (Valor).
# O Actor decide a ação, o Critic avalia o estado. Usado por algoritmos como PPO e A2C.

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from config.config import ConfiguracaoGlobal

class RedeAtorCritico(nn.Module):
    """
    Combina uma rede de política (Actor) e uma rede de valor (Critic).
    Pode compartilhar camadas iniciais ou serem separadas. Aqui optamos por cabeças separadas
    que recebem o mesmo vetor de estado do Agregador de Features.
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int = 256):
        """
        Args:
            input_dim (int): Tamanho do vetor de estado (vindo do FeatureAggregator).
            n_actions (int): Número de ações possíveis (Discretas).
            hidden_dim (int): Tamanho da camada oculta interna.
        """
        super(RedeAtorCritico, self).__init__()
        
        # Cabeça do Crítico (Value Function V(s))
        self.critic = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1) # Retorna um escalar: valor do estado
        )
        
        # Cabeça do Ator (Policy Function pi(a|s))
        self.actor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, n_actions),
            nn.Softmax(dim=-1) # Probabilidades para ações discretas
        )

    def forward(self) -> None:
        raise NotImplementedError("Use 'obter_valor' ou 'obter_acao_e_valor' individualmente.")

    def obter_valor(self, estado: torch.Tensor) -> torch.Tensor:
        """Retorna a estimativa de valor V(s)."""
        return self.critic(estado)

    def obter_acao_e_valor(self, estado: torch.Tensor, acao: torch.Tensor = None):
        """
        Retorna a ação amostrada, seu log_prob e o valor do estado.
        Durante treino, passamos a ação tomada anteriormente para calcular log_prob de novo.
        """
        logits = self.actor(estado)
        probs = Categorical(probs=logits) # Distribuição Categórica para ações discretas
        
        if acao is None:
            acao = probs.sample()
            
        log_prob = probs.log_prob(acao)
        entropia = probs.entropy()
        valor = self.critic(estado)
        
        return acao, log_prob, entropia, valor

class RedeAtorContinuo(nn.Module):
    """
    Alternativa para espaços de ação contínuos (ex: alocação de portfólio 0% a 100%).
    Produz média e desvio padrão para uma Normal.
    """
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(1, action_dim)) # Aprendível, mas independente do estado inicial

    def forward(self, estado):
        x = self.base(estado)
        mu = torch.tanh(self.mu(x)) # Ações normalizadas entre -1 e 1 tipicamente
        std = torch.exp(self.log_std)
        dist = Normal(mu, std)
        return dist
