# models/rl_agents/transformer_policy.py
# Autor: Luiz Tiago Wilcke
# Descrição: Política RL baseada em Transformer.
# Integra o Encoder Numérico, Agregador de Features e Cabeças Actor-Critic.

import torch
import torch.nn as nn
from torch.distributions import Categorical

from models.feature_extraction.transformer_encoder import TransformerEncoderNumerico
from models.feature_extraction.feature_aggregator import AgregadorDeFeatures
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class TransformerPolicy(nn.Module):
    """
    Substitui a RedeAtorCritico simples (MLP).
    Processa sequências temporais completas antes da decisão.
    """

    def __init__(self, 
                 input_dim_time_series: int, 
                 n_actions: int, 
                 dim_nlp: int = 3, 
                 dim_macro: int = 5,
                 hidden_dim: int = 512):
        super(TransformerPolicy, self).__init__()
        
        # 1. Extrator de Features Temporal (Transformer)
        self.encoder = TransformerEncoderNumerico(
            input_dim=input_dim_time_series,
            d_model=ConfiguracaoGlobal.DIMENSAO_MODELO_TRANSFORMER
        )
        
        # 2. Agregador Multimodal
        self.aggregator = AgregadorDeFeatures(
            d_model_transformer=ConfiguracaoGlobal.DIMENSAO_MODELO_TRANSFORMER,
            dim_nlp=dim_nlp,
            dim_macro=dim_macro,
            output_dim=hidden_dim
        )
        
        # 3. Cabeças de Actor-Critic (recebem 'hidden_dim' que é a saída do aggregator)
        
        # Critic (Value Function)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Actor (Policy Function)
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
            nn.Softmax(dim=-1)
        )
        
        logger.info("Transformer Policy construída com sucesso.")

    def forward(self):
        raise NotImplementedError

    def _processar_estado(self, estado_ts, estado_nlp=None, estado_macro=None):
        """
        Passa os inputs pelas camadas iniciais para obter o embedding de estado.
        """
        # Se NLP/Macro não forem passados, gerar zeros (fallback/simplificação)
        if estado_nlp is None:
            estado_nlp = torch.zeros(estado_ts.size(0), 3).to(estado_ts.device)
        if estado_macro is None:
            estado_macro = torch.zeros(estado_ts.size(0), 5).to(estado_ts.device)
            
        # 1. Transformer
        # estado_ts shape esperado: [batch, seq_len, features]
        if estado_ts.dim() == 2: # Se vier flat [batch, seq*feat] ou algo assim, precisa reshape.
            # Assumindo que o ambiente entrega [batch, seq, feat] corretamente.
            pass
            
        transformer_out = self.encoder(estado_ts)
        
        # 2. Agregação
        state_embedding = self.aggregator(transformer_out, estado_nlp, estado_macro)
        
        return state_embedding

    def obter_valor(self, estado_ts, estado_nlp=None, estado_macro=None) -> torch.Tensor:
        """Retorna V(s)."""
        emb = self._processar_estado(estado_ts, estado_nlp, estado_macro)
        return self.critic_head(emb)

    def obter_acao_e_valor(self, estado_ts, acao=None, estado_nlp=None, estado_macro=None):
        """
        Retorna: acao, log_prob, entropia, valor
        """
        emb = self._processar_estado(estado_ts, estado_nlp, estado_macro)
        
        # Actor
        logits = self.actor_head(emb)
        probs = Categorical(probs=logits)
        
        if acao is None:
            acao = probs.sample()
            
        log_prob = probs.log_prob(acao)
        entropia = probs.entropy()
        
        # Critic
        valor = self.critic_head(emb)
        
        return acao, log_prob, entropia, valor
