# utils/plotting_utils.py
# Autor: Luiz Tiago Wilcke
# Descrição: Utilitários de Plotagem para Visualização Financeira.

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from config.config import ConfiguracaoGlobal

class PlotterFinanceiro:
    
    def __init__(self):
        # Estilo "Premium" / Dark Mode
        plt.style.use('dark_background')
        sns.set_palette("husl")
        self.cores = {
            'alta': '#00fea0', # Verde Neon
            'baixa': '#ff4d4d', # Vermelho Neon
            'neutro': '#cccccc',
            'fundo': '#1e1e1e'
        }

    def plotar_curva_patrimonio(self, historico: list, titulo: str, salvar_em: str = None):
        """Plota a evolução do saldo."""
        plt.figure(figsize=(12, 6))
        plt.plot(historico, color=self.cores['alta'], linewidth=2)
        plt.title(titulo, fontsize=16, fontweight='bold')
        plt.xlabel("Tempo (Steps)")
        plt.ylabel("Patrimônio ($)")
        plt.grid(alpha=0.2)
        
        if salvar_em:
            plt.savefig(salvar_em, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plotar_candlestick(self, df: pd.DataFrame, n_candles: int = 100):
        """Simplificação de plot de candles."""
        # Implementação completa exigiria mplfinance, aqui faremos um plot simples
        subset = df.tail(n_candles).reset_index(drop=True)
        plt.figure(figsize=(12, 6))
        plt.plot(subset['mid_price'], label='Preço Médio', color='white')
        
        if 'bb_upper' in subset.columns:
            plt.plot(subset['bb_upper'], color='gray', linestyle='--', alpha=0.5)
            plt.plot(subset['bb_lower'], color='gray', linestyle='--', alpha=0.5)
            plt.fill_between(subset.index, subset['bb_lower'], subset['bb_upper'], color='gray', alpha=0.1)
            
        plt.title(f"Últimos {n_candles} Candles e Bandas de Bollinger")
        plt.legend()
        plt.show()

    def plotar_distribuicao_retornos(self, retornos: list, salvar_em: str = None):
        plt.figure(figsize=(10, 6))
        sns.histplot(retornos, kde=True, color='cyan', bins=50)
        plt.title("Distribuição de Retornos")
        if salvar_em:
            plt.savefig(salvar_em)
