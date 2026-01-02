# models/feature_extraction/feature_aggregator.py
# Autor: Luiz Tiago Wilcke
# Descrição: Agregador de Features Multi-Modais.
# Funde representaçoes do Transformer (Série Temporal), NLP (Sentimento) e Macroeconomia.

import torch
import torch.nn as nn

from config.config import ConfiguracaoGlobal
from utils.logger import logger

class AgregadorDeFeatures(nn.Module):
    """
    Responsável por combinar todas as entradas do sistema em um único vetor de estado
    que será consumido pelas redes Actor-Critic do Agente de RL.
    """

    def __init__(self, 
                 d_model_transformer: int,
                 dim_nlp: int = 3, # Positivo, Negativo, Neutro
                 dim_macro: int = 5, # Diferenciais de juros, inflação, etc.
                 output_dim: int = 256):
        """
        Args:
            d_model_transformer (int): Dimensão de saída do Transformer.
            dim_nlp (int): Dimensão do vetor de sentimento.
            dim_macro (int): Dimensão do vetor macroeconômico.
            output_dim (int): Tamanho do vetor de estado final ($s_t$).
        """
        super(AgregadorDeFeatures, self).__init__()
        
        # Dimensão total concatenada
        # Nota: O Transformer retorna [batch, seq, d_model]. Usaremos apenas o último passo (seq -1)
        # ou uma média (Global Average Pooling). Vamos usar GAP aqui para robustez.
        self.input_concat_dim = d_model_transformer + dim_nlp + dim_macro
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.input_concat_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.Tanh() # Normaliza estado entre -1 e 1 para estabilidade do RL
        )
        
        logger.info(f"Agregador de Features inicializado. Input Total: {self.input_concat_dim} -> Output: {output_dim}")

    def forward(self, 
                transformer_out: torch.Tensor, 
                nlp_vec: torch.Tensor, 
                macro_vec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            transformer_out: [batch, seq_len, d_model]
            nlp_vec: [batch, dim_nlp] (Se não tiver batch, unsqueeze é feito)
            macro_vec: [batch, dim_macro]
            
        Returns:
            Tensor: [batch, output_dim] - Estado Agregado para o Agente.
        """
        # Processamento da Saída do Transformer
        # Estratégia: Usar o último token (semelhante ao [CLS] ou next-token prediction)
        # transformer_context = transformer_out[:, -1, :] 
        
        # Estratégia Alternativa: Global Average Pooling sobre a dimensão temporal
        transformer_context = torch.mean(transformer_out, dim=1)
        
        # Garante que vetores auxiliares tenham dimensão de batch correta
        if nlp_vec.dim() == 1:
            nlp_vec = nlp_vec.unsqueeze(0).repeat(transformer_context.size(0), 1)
        if macro_vec.dim() == 1:
            macro_vec = macro_vec.unsqueeze(0).repeat(transformer_context.size(0), 1)
            
        # Concatenação
        # [batch, d_model + dim_nlp + dim_macro]
        combined = torch.cat([transformer_context, nlp_vec, macro_vec], dim=1)
        
        # Fusão e Projeção
        state = self.fusion_layer(combined)
        
        return state
