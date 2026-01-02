# models/feature_extraction/attention_mechanisms.py
# Autor: Luiz Tiago Wilcke
# Descrição: Implementação de Multi-Head Self-Attention.
# O componente central que permite ao modelo relacionar diferentes pontos no tempo.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from config.config import ConfiguracaoGlobal
from utils.logger import logger

class MultiCabecaAtencao(nn.Module):
    """
    Camada de Multi-Head Attention customizada.
    Divide o embedding em múltiplas 'cabeças' para capturar diferentes tipos de relações.
    """

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        """
        Args:
            d_model (int): Dimensão total do modelo.
            n_head (int): Número de cabeças de atenção.
        """
        super(MultiCabecaAtencao, self).__init__()
        assert d_model % n_head == 0, "d_model deve ser divisível por n_head"
        
        self.d_head = d_model // n_head
        self.n_head = n_head
        self.d_model = d_model
        
        # Projeções lineares para Query, Key e Value
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # Projeção final de saída
        self.fc_out = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        logger.info(f"Multi-Head Attention inicializada: {n_head} cabeças, d_head={self.d_head}")

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query, key, value: Tensores de entrada [batch_size, seq_len, d_model]
            mask: Máscara opcional para ignorar padding ou dados futuros [batch_size, 1, seq_len, seq_len]
        """
        batch_size = query.shape[0]
        
        # 1. Projeções Lineares
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        
        # 2. Dividir em cabeças (reshape)
        # [batch_size, seq_len, n_head, d_head] -> [batch_size, n_head, seq_len, d_head]
        Q = Q.view(batch_size, -1, self.n_head, self.d_head).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.n_head, self.d_head).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.n_head, self.d_head).permute(0, 2, 1, 3)
        
        # 3. Calcular Score de Atenção (Scaled Dot-Product Attention)
        # energy: [batch_size, n_head, seq_len, seq_len]
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / (self.d_head ** 0.5)
        
        if mask is not None:
             energy = energy.masked_fill(mask == 0, float("-1e20"))
             
        attention = torch.softmax(energy, dim=-1)
        attention = self.dropout(attention)
        
        # 4. Aplicar atenção aos Values
        # x: [batch_size, n_head, seq_len, d_head]
        x = torch.matmul(attention, V)
        
        # 5. Concatenar cabeças e passar pela linear final
        # [batch_size, seq_len, n_head * d_head]
        x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.d_model)
        
        return self.fc_out(x)

class MecanismoAtencaoSimples(nn.Module):
    """
    Single-Head Attention para casos mais simples ou debugging.
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x):
        scores = self.linear(x)
        weights = F.softmax(scores, dim=1)
        return (x * weights).sum(dim=1)
