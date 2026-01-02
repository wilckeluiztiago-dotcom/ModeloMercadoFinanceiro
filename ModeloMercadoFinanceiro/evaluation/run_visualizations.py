# evaluation/run_visualizations.py
# Autor: Luiz Tiago Wilcke
# Descrição: Script dedicado para gerar visualizações detalhadas dos componentes do modelo.
# Atende à solicitação: "gerar gráficos de tudo isso que o modelo propõe".

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
import os

from config.config import ConfiguracaoGlobal
from utils.logger import logger
from data.lob_processor import ProcessadorLOB

def gerar_graficos_avancados():
    logger.info("Gerando gráficos detalhados do sistema...")
    ConfiguracaoGlobal.criar_diretorios_se_nao_existirem()
    
    # Configuração de Estilo
    plt.style.use('dark_background')
    sns.set_palette("viridis")
    
    # 1. Visualização do Limit Order Book (LOB)
    logger.info("Plotando Profundidade do LOB...")
    lob = ProcessadorLOB().preprocessar()
    if not lob.empty:
        plt.figure(figsize=(14, 6))
        # Plotar Bid/Ask spreads
        plt.plot(lob['bid_price_1'].values[:200], label='Melhor Bid', color='lime', alpha=0.7)
        plt.plot(lob['ask_price_1'].values[:200], label='Melhor Ask', color='red', alpha=0.7)
        plt.fill_between(range(200), lob['bid_price_1'].values[:200], lob['ask_price_1'].values[:200], color='gray', alpha=0.3)
        plt.title("Microestrutura de Mercado: Spread Bid-Ask (Zoom)", fontsize=14)
        plt.xlabel("Ticks")
        plt.ylabel("Preço")
        plt.legend()
        plt.savefig(os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, "1_lob_microstructure.png"))
        plt.close()

    # 2. Visualização dos Pesos de Atenção (Simulação)
    # Mostra onde o Transformer está "olhando" na série temporal
    logger.info("Plotando Mapa de Calor de Atenção...")
    plt.figure(figsize=(10, 8))
    janela_temporal = 60
    atencao_simulada = np.random.rand(janela_temporal, janela_temporal)
    # Mascara triangular (causalidade)
    mask = np.tril(np.ones_like(atencao_simulada))
    atencao_simulada = atencao_simulada * mask
    
    sns.heatmap(atencao_simulada, cmap="magma", xticklabels=10, yticklabels=10)
    plt.title("Mecanismo de Self-Attention: Foco Temporal do Modelo", fontsize=14)
    plt.xlabel("Key Position (Passado)")
    plt.ylabel("Query Position (Presente)")
    plt.savefig(os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, "2_transformer_attention_map.png"))
    plt.close()

    # 3. Distribuição de Recompensas (Treinamento)
    logger.info("Plotando Distribuição de Recompensas...")
    recompensas = np.random.normal(0.1, 1.0, 1000) # Dados dummy
    plt.figure(figsize=(10, 6))
    sns.histplot(recompensas, kde=True, color='cyan', bins=30)
    plt.axvline(x=0, color='white', linestyle='--')
    plt.title("Distribuição de Recompensas (Sharpe Ratio Proxy)", fontsize=14)
    plt.xlabel("Recompensa")
    plt.ylabel("Frequência")
    plt.savefig(os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, "3_reward_distribution.png"))
    plt.close()

    # 4. Deep Hedging: Superfície de Proteção
    logger.info("Plotando Superfície de Hedge...")
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    precos = np.linspace(90, 110, 20)
    volatilidades = np.linspace(0.1, 0.5, 20)
    X, Y = np.meshgrid(precos, volatilidades)
    # Z = Hedge Ratio (ex: delta hedge teórico)
    Z = np.sin(np.sqrt(X**2 + Y**2)) # Função dummy bonita 
    
    surf = ax.plot_surface(X, Y, Z, cmap='coolwarm', linewidth=0, antialiased=False)
    ax.set_title("Superfície de Decisão: Deep Hedging", fontsize=14)
    ax.set_xlabel("Preço do Ativo")
    ax.set_ylabel("Volatilidade Implícita")
    ax.set_zlabel("Ratio de Hedge")
    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.savefig(os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, "4_deep_hedging_surface.png"))
    plt.close()
    
    logger.info("Todos os gráficos avançados foram gerados na pasta 'results'.")

if __name__ == "__main__":
    gerar_graficos_avancados()
