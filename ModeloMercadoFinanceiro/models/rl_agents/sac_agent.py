# models/rl_agents/sac_agent.py
# Autor: Luiz Tiago Wilcke
# Descrição: Agente SAC (Soft Actor-Critic).
# Algoritmo Off-Policy que maximiza entropia para maior exploração e robustez.

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from models.rl_agents.rl_agent_base import AgenteRLBase
from models.rl_agents.replay_buffer import ReplayBufferSimples
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class RedeQSoft(nn.Module):
    """Rede Q-Function para SAC (duas redes para evitar superestimação)."""
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        # Concatena estado e ação
        input_dim = obs_dim + act_dim
        
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, obs, action):
        xu = torch.cat([obs, action], dim=1)
        return self.q1(xu), self.q2(xu)

class RedePoliticaGaussiana(nn.Module):
    """Política Gaussiana para ações contínuas no SAC."""
    def __init__(self, obs_dim, act_dim, hidden_dim=256, log_std_min=-20, log_std_max=2):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.rede = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.mu_layer = nn.Linear(hidden_dim, act_dim)
        self.log_std_layer = nn.Linear(hidden_dim, act_dim)
        
    def forward(self, obs):
        x = self.rede(obs)
        mu = self.mu_layer(x)
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return mu, std
        
    def sample(self, obs):
        mu, std = self.forward(obs)
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample()  # Reparameterization trick
        action = torch.tanh(x_t) # Squashing para [-1, 1]
        
        # Correção log-prob para tanh
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob

class AgenteSAC(AgenteRLBase):
    def __init__(self, observation_space, action_space):
        # Nota: SAC é nativo para continuous actions. Se action_space for discreto, precisaria Gumbel-Softmax.
        # Vamos assumir aqui uma versão contínua para alocação de portfólio.
        super().__init__(observation_space, action_space)
        self.obs_dim = observation_space[1]
        self.act_dim = action_space if isinstance(action_space, int) else action_space.shape[0]
        
        self.gamma = 0.99
        self.tau = 0.005
        self.alpha = 0.2
        
        self.policy = RedePoliticaGaussiana(self.obs_dim, self.act_dim).to(self.dispositivo)
        self.q_net = RedeQSoft(self.obs_dim, self.act_dim).to(self.dispositivo)
        self.q_target = RedeQSoft(self.obs_dim, self.act_dim).to(self.dispositivo)
        self.q_target.load_state_dict(self.q_net.state_dict())
        
        self.policy_optim = optim.Adam(self.policy.parameters(), lr=3e-4)
        self.q_optim = optim.Adam(self.q_net.parameters(), lr=3e-4)
        
        self.replay_buffer = ReplayBufferSimples(capacidade_maxima=100000, obs_dim=self.obs_dim, act_dim=self.act_dim)

    def selecionar_acao(self, estado, deterministico=False):
        with torch.no_grad():
            estado_t = torch.FloatTensor(estado).to(self.dispositivo).unsqueeze(0)
            if deterministico:
                mu, _ = self.policy(estado_t)
                action = torch.tanh(mu)
            else:
                action, _ = self.policy.sample(estado_t)
        return action.cpu().numpy()[0]

    def treinar(self, batch_size=64):
        if self.replay_buffer.tamanho < batch_size:
            return
            
        lote = self.replay_buffer.amostrar(batch_size)
        obs = torch.FloatTensor(lote['estados']).to(self.dispositivo)
        next_obs = torch.FloatTensor(lote['proximos_estados']).to(self.dispositivo)
        act = torch.FloatTensor(lote['acoes']).to(self.dispositivo)
        rew = torch.FloatTensor(lote['recompensas']).unsqueeze(1).to(self.dispositivo)
        done = torch.FloatTensor(lote['dones']).unsqueeze(1).to(self.dispositivo)
        
        # 1. Atualizar Crítico
        with torch.no_grad():
            next_action, next_log_prob = self.policy.sample(next_obs)
            q1_next, q2_next = self.q_target(next_obs, next_action)
            min_q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            q_target = rew + (1 - done) * self.gamma * min_q_next
            
        q1, q2 = self.q_net(obs, act)
        q_loss = nn.MSELoss()(q1, q_target) + nn.MSELoss()(q2, q_target)
        
        self.q_optim.zero_grad()
        q_loss.backward()
        self.q_optim.step()
        
        # 2. Atualizar Ator
        action_new, log_prob_new = self.policy.sample(obs)
        q1_new, q2_new = self.q_net(obs, action_new)
        min_q_new = torch.min(q1_new, q2_new)
        
        policy_loss = (self.alpha * log_prob_new - min_q_new).mean()
        
        self.policy_optim.zero_grad()
        policy_loss.backward()
        self.policy_optim.step()
        
        # 3. Soft Update Target
        for param, target_param in zip(self.q_net.parameters(), self.q_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def salvar_modelo(self, caminho):
        pass
    def carregar_modelo(self, caminho):
        pass
