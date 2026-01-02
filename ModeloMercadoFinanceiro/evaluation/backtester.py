# evaluation/backtester.py
# Autor: Luiz Tiago Wilcke
# Descrição: Sistema de Backtesting.
# Carrega um modelo treinado e executa em dados de teste sem atualizar os pesos.

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from config.config import ConfiguracaoGlobal
from utils.logger import logger
from training.trainer import AgentePPO, TransformerPolicy, AmbienteMercadoFinanceiro, ProcessadorLOB, GeradorIndicadoresTecnicos

def executar_backtest():
    logger.info("Iniciando Backtest...")
    
    # 1. Carregar Dados (Idealmente separar Test set, aqui usaremos o mesmo gerador para demo)
    proc = ProcessadorLOB()
    df = proc.preprocessar()
    gen = GeradorIndicadoresTecnicos()
    df = gen.adicionar_todos_indicadores(df)
    
    # Pegar os últimos 20% como teste
    corte = int(len(df) * 0.8)
    df_teste = df.iloc[corte:]
    
    if df_teste.empty:
        logger.error("Dados de teste insuficientes.")
        return

    cols_numericas = df_teste.select_dtypes(include=[np.number]).columns
    env = AmbienteMercadoFinanceiro(df_teste[cols_numericas], saldo_inicial=100_000.0)
    
    # 2. Carregar Agente
    n_actions = env.action_space.n
    input_dim = env.observation_space.shape[1]
    
    agente = AgentePPO(env.observation_space.shape, n_actions)
    agente.politica = TransformerPolicy(input_dim, n_actions).to(ConfiguracaoGlobal.DISPOSITIVO)
    
    # Carregar pesos
    caminho_modelo = os.path.join(ConfiguracaoGlobal.DIRETORIO_CHECKPOINTS, "melhor_modelo_ppo.pth")
    if os.path.exists(caminho_modelo):
        agente.politica.load_state_dict(torch.load(caminho_modelo))
        logger.info(f"Modelo carregado de {caminho_modelo}")
    else:
        logger.warning("Modelo não encontrado. Usando pesos aleatórios (Resultados serão ruins).")
    
    # 3. Execução
    obs, info = env.reset()
    done = False
    historico_valor = [info['valor_carteira']]
    
    logger.info("Executando simulação passo a passo...")
    
    while not done:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(ConfiguracaoGlobal.DISPOSITIVO)
        
        # Ação Determinística (Sem exploração)
        acao, _, _, _ = agente.politica.obter_acao_e_valor(obs_tensor)
        
        obs, reward, done, _, info = env.step(acao.item())
        historico_valor.append(info['valor_carteira'])
        
    # 4. Resultados e Plot
    retorno_final = (historico_valor[-1] - historico_valor[0]) / historico_valor[0] * 100
    logger.info(f"Backtest Concluído.")
    logger.info(f"Saldo Inicial: {historico_valor[0]:.2f}")
    logger.info(f"Saldo Final: {historico_valor[-1]:.2f}")
    logger.info(f"Retorno Total: {retorno_final:.2f}%")
    
    # Debug Plot (Salvar imagem)
    plt.figure(figsize=(10, 6))
    plt.plot(historico_valor, label='Valor da Carteira')
    plt.title(f"Backtest - Modelo Transformer RL (Retorno: {retorno_final:.2f}%)")
    plt.xlabel("Steps")
    plt.ylabel("Capital ($)")
    plt.legend()
    plt.grid(True)
    
    caminho_img = os.path.join(ConfiguracaoGlobal.DIRETORIO_RESULTADOS, "backtest_equity_curve.png")
    plt.savefig(caminho_img)
    logger.info(f"Gráfico salvo em {caminho_img}")

if __name__ == "__main__":
    executar_backtest()
