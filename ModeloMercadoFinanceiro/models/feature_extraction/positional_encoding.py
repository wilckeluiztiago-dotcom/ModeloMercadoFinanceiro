# models/feature_extraction/positional_encoding.py
# Autor: Luiz Tiago Wilcke
# Descrição: Implementação de Positional Encoding.
# Transforma a ordem temporal dos dados em vetores aditivos para o Transformer.

import torch
import torch.nn as nn
import math
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class CodificacaoPosicional(nn.Module):
    """
    Injeta informações sobre a posição relativa ou absoluta dos tokens na sequência.
    Essencial para Transformers pois eles não possuem noção inerente de ordem.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model (int): Dimensão do embedding (feature size).
            max_len (int): Tamanho máximo da sequência.
            dropout (float): Taxa de dropout aplicada após somar o encoding.
        """
        super(CodificacaoPosicional, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Cria matriz de codificação posicional
        pe = torch.zeros(max_len, d_model)
        posicao = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Aplica Seno nas posições pares e Cosseno nas ímpares
        pe[:, 0::2] = torch.sin(posicao * div_term)
        pe[:, 1::2] = torch.cos(posicao * div_term)
        
        # Adiciona dimensão de batch (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # Registra como buffer (não é parâmetro treinável, mas faz parte do estado)
        self.register_buffer('pe', pe)
        
        logger.info(f"Codificação Posicional inicializada: d_model={d_model}, max_len={max_len}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): Sequência de entrada de dimensão [batch_size, seq_len, d_model].
            
        Returns:
            Tensor: Sequência com informação posicional adicionada.
        """
        # x.size(1) é o comprimento da sequência atual
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class LearnablePositionalEncoding(nn.Module):
    """
    Alternativa: Codificação posicional treinável, onde o modelo aprende os melhores embeddings de posição.
    Às vezes funciona melhor para dados financeiros que não têm periodicidade fixa clara como NLP.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))
        self.dropout = nn.Dropout(p=dropout)
        logger.info("Codificação Posicional Treinável inicializada.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_embedding[:, :x.size(1), :]
        return self.dropout(x)
