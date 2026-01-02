# models/risk/deep_hedging.py
# Autor: Luiz Tiago Wilcke
# Descrição: Módulo de Deep Hedging.
# Utiliza uma rede neural secundária (ou regras baseadas em gregas) para sugerir proteções.

import torch
import torch.nn as nn
from utils.logger import logger

class DeepHedger(nn.Module):
    """
    Rede neural que recebe o estado do mercado e a posição do portfolio
    e sugere a quantidade ótima de instrumentos de hedge (ex: Puts OTM).
    """

    def __init__(self, input_dim: int, n_instrumentos_hedge: int = 2):
        super(DeepHedger, self).__init__()
        
        self.rede = nn.Sequential(
            nn.Linear(input_dim + 1, 64), # +1 para a posição atual
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_instrumentos_hedge),
            nn.Sigmoid() # Saída entre 0 e 1 (porcentagem do portfólio a proteger ou quantidade)
        )
        logger.info("Deep Hedger inicializado.")

    def sugerir_hedge(self, estado_mercado: torch.Tensor, posicao_atual: float):
        """
        Retorna vetor de alocação em hedge.
        """
        # Concatena estado + posição
        pos_tensor = torch.tensor([[posicao_atual]], dtype=torch.float32).to(estado_mercado.device)
        entrada = torch.cat([estado_mercado, pos_tensor], dim=1)
        
        sugestao = self.rede(entrada)
        return sugestao

    def calcular_custo_hedge(self, sugestao, precos_opcoes):
        """Simula o custo de comprar as opções sugeridas."""
        return (sugestao * precos_opcoes).sum()
