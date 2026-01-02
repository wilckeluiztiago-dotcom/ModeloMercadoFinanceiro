# models/feature_extraction/transformer_encoder.py
# Autor: Luiz Tiago Wilcke
# Descrição: Encoder Transformer Numérico.
# Compõe a Camada de Extração de Features processando séries temporais financeiras.

import torch
import torch.nn as nn
from typing import Optional

from models.feature_extraction.attention_mechanisms import MultiCabecaAtencao
from models.feature_extraction.positional_encoding import CodificacaoPosicional
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class BlocoEncoder(nn.Module):
    """
    Um único bloco (camada) do Encoder Transformer.
    Contém: Multi-Head Altention -> Add & Norm -> Feed Forward -> Add & Norm
    """
    def __init__(self, d_model: int, n_head: int, dim_feedforward: int, dropout: float):
        super(BlocoEncoder, self).__init__()
        self.attention = MultiCabecaAtencao(d_model, n_head, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(), # GELU é frequentemente preferido sobre ReLU em Transformers modernos (BERT/GPT)
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Sub-camada de Atenção com conexão residual e normalização
        _x = x
        x = self.attention(x, x, x, mask)
        x = self.norm1(_x + self.dropout(x))
        
        # Sub-camada Feed Forward com conexão residual e normalização
        _x = x
        x = self.feed_forward(x)
        x = self.norm2(_x + x)
        
        return x

class TransformerEncoderNumerico(nn.Module):
    """
    O Modelo Completo de Extração de Features baseado em Transformer.
    Recebe a série temporal bruta (preprocessada) e retorna um vetor de estado (embedding) denso.
    """
    def __init__(
        self, 
        input_dim: int, 
        d_model: int = ConfiguracaoGlobal.DIMENSAO_MODELO_TRANSFORMER, 
        n_head: int = ConfiguracaoGlobal.NUMERO_CABECAS_ATENCAO, 
        num_layers: int = ConfiguracaoGlobal.NUMERO_CAMADAS_ENCODER, 
        dim_feedforward: int = ConfiguracaoGlobal.DIMENSAO_FEEDFORWARD, 
        dropout: float = ConfiguracaoGlobal.DROPOUT_TRANSFORMER,
        max_len: int = ConfiguracaoGlobal.TAMANHO_JANELA_TEMPORAL
    ):
        """
        Args:
            input_dim (int): Número de features por passo de tempo (preço, volume, indicadores).
        """
        super(TransformerEncoderNumerico, self).__init__()
        
        # Camada de entrada para projetar as features na dimensão do modelo
        self.embedding_entrada = nn.Linear(input_dim, d_model)
        
        # Codificação Posicional
        self.pos_encoder = CodificacaoPosicional(d_model, max_len=max_len, dropout=dropout)
        
        # Pilha de Blocos Encoder
        self.camadas = nn.ModuleList([
            BlocoEncoder(d_model, n_head, dim_feedforward, dropout) 
            for _ in range(num_layers)
        ])
        
        # Opcional: Camada final de pooling ou apenas retornar a sequência
        # Aqui vamos retornar a sequência completa e deixar o 'FeatureAggregator' decidir como usar
        
        logger.info(f"Transformer Encoder criado: {num_layers} camadas, input_dim={input_dim} -> d_model={d_model}")

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            src (Tensor): [batch_size, seq_len, input_dim]
            
        Returns:
            Tensor: [batch_size, seq_len, d_model] - Representação latente da série temporal.
        """
        # Projeção inicial
        x = self.embedding_entrada(src)
        
        # Adicionar informação posicional
        x = self.pos_encoder(x)
        
        # Passar pelas camadas do Encoder
        for camada in self.camadas:
            x = camada(x, mask)
            
        return x

if __name__ == "__main__":
    # Teste de dimensionalidade
    batch_size = 32
    seq_len = 60
    input_features = 15 # ex: OHLCV + 10 indicadores
    
    modelo = TransformerEncoderNumerico(input_dim=input_features)
    dummy_input = torch.randn(batch_size, seq_len, input_features)
    
    output = modelo(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape (Latent State): {output.shape}")
