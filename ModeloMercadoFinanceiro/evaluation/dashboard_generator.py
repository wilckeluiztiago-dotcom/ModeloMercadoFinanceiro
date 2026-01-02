# evaluation/dashboard_generator.py
# Autor: Luiz Tiago Wilcke
# Descrição: Gerador de Dashboard Interativo.
# Cria um arquivo HTML contendo gráficos interativos de todas as métricas do modelo.

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import os
from config.config import ConfiguracaoGlobal
from utils.logger import logger

class DashboardGenerator:
    """
    Classe para criação de relatórios visuais ricos em HTML.
    Usa Plotly para interatividade.
    """

    def __init__(self, historico_valores, historico_precos, historico_acoes, dict_moedas=None, historico_cesto=None):
        self.valores = historico_valores
        self.precos = historico_precos
        self.acoes = historico_acoes # 0=Buy, 1=Sell, 2=Hold
        self.dict_moedas = dict_moedas if dict_moedas is not None else {}
        self.historico_cesto = historico_cesto if historico_cesto is not None else []

    def gerar_html(self, nome_arquivo="dashboard_performance.html"):
        logger.info("Gerando dashboard interativo...")
        
        fig = make_subplots(
            rows=4, cols=1, 
            shared_xaxes=True, 
            vertical_spacing=0.08,
            subplot_titles=("Evolução do Patrimônio", "Execuções de Trade no Preço", "Cesto de Moedas", "Moedas Individuais (Forex)"),
            row_width=[0.3, 0.2, 0.3, 0.2],
            specs=[[{}], [{}], [{}], [{}]]
        )

        # 1. Curva de Patrimônio
        fig.add_trace(
            go.Scatter(y=self.valores, mode='lines', name='Equity', line=dict(color='#00ff00', width=2)),
            row=1, col=1
        )

        # 2. Preço do Ativo
        fig.add_trace(
            go.Scatter(y=self.precos, mode='lines', name='Preço Ativo', line=dict(color='white', width=1)),
            row=2, col=1
        )
        
        # 3. Marcadores de Compra/Venda
        compras_x = [i for i, a in enumerate(self.acoes) if a == 0]
        compras_y = [self.precos[i] for i in compras_x]
        
        vendas_x = [i for i, a in enumerate(self.acoes) if a == 1]
        vendas_y = [self.precos[i] for i in vendas_x]
        
        fig.add_trace(
            go.Scatter(
                x=compras_x, y=compras_y, 
                mode='markers', name='Compra', 
                marker=dict(symbol='triangle-up', size=10, color='lime')
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=vendas_x, y=vendas_y, 
                mode='markers', name='Venda', 
                marker=dict(symbol='triangle-down', size=10, color='red')
            ),
            row=2, col=1
        )

        # 4. Cesto de Moedas
        if len(self.historico_cesto) > 0:
            fig.add_trace(
                go.Scatter(y=self.historico_cesto, mode='lines', name='Cesto Moedas', line=dict(color='#FFD700', width=2)),
                row=3, col=1
            )

        # 5. Moedas Individuais
        colors = ['#00FFFF', '#FF00FF', '#FFA500', '#ADFF2F'] # Cyan, Magenta, Orange, GreenYellow
        if self.dict_moedas:
            for idx, (moeda, valores) in enumerate(self.dict_moedas.items()):
                cor = colors[idx % len(colors)]
                fig.add_trace(
                    go.Scatter(y=valores, mode='lines', name=f'{moeda}', line=dict(color=cor, width=1.5)),
                    row=4, col=1
                )

        # Layout Dark Mode
        fig.update_layout(
            template="plotly_dark",
            title_text=f"Dashboard Performance Avançado - {ConfiguracaoGlobal.NOME_PROJETO}",
            height=1200
        )
        
        caminho = os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, nome_arquivo)
        fig.write_html(caminho)
        logger.info(f"Dashboard salvo em: {caminho}")

if __name__ == "__main__":
    # Teste
    vals = [1000 + i + (i%10)*10 for i in range(100)]
    prices = [100 + (i%5)*2 for i in range(100)]
    acts = [0 if i%10==0 else 1 if i%15==0 else 2 for i in range(100)]
    
    dash = DashboardGenerator(vals, prices, acts)
    dash.gerar_html("dashboard_teste.html")
