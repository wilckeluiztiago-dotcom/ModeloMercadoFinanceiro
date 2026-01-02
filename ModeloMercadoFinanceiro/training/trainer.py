# training/trainer.py
# Autor: Luiz Tiago Wilcke
# Descrição: Script Principal de Treinamento.
# Orquestra todo o fluxo: Load Data -> Init Env -> Init Agent -> Loop (Rollout -> Learn).

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import os

from config.config import ConfiguracaoGlobal
from utils.logger import logger
from utils.utils import definir_semente_reprodutibilidade

# Módulos de Dados
from data.lob_processor import ProcessadorLOB
from data.tech_indicators import GeradorIndicadoresTecnicos

from data.forex_data import ForexDataLoader
from data.macro_data import MacroDataLoader

# Ambiente
from environment.market_env import AmbienteMercadoFinanceiro

# Agente e Modelo
from models.rl_agents.ppo_agent import AgentePPO
from models.rl_agents.transformer_policy import TransformerPolicy

def treinar_modelo():
    logger.info("Iniciando Pipeline de Treinamento...")
    definir_semente_reprodutibilidade(ConfiguracaoGlobal.SEMENTE_ALEATORIA)
    
    # 1. Carregar e Processar Dados
    logger.info("Etapa 1: Carregamento de Dados")
    proc_lob = ProcessadorLOB()
    df = proc_lob.preprocessar()
    
    # Adicionar Dados Forex
    logger.info("Etapa 1.1: Carregamento de Dados Forex")
    proc_forex = ForexDataLoader()

    df_forex = proc_forex.preprocessar()

    # Adicionar Dados Macro
    logger.info("Etapa 1.2: Carregamento de Dados Macro")
    proc_macro = MacroDataLoader()
    df_macro = proc_macro.preprocessar()
    
    # Merge LOB + Forex (usando índice de data)
    # Assumindo que ambos tenham índice datetime ou coluna date compatível. 
    # O LOB costuma ser intraday de alta frequência e o Forex diário neste exemplo.
    # Vamos fazer um merge asof ou forward fill do forex para cada timestamps do LOB.
    
    # Se df não tem datetime index mas tem coluna time, ajustamos:
    if 'timestamp' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
         df['datetime'] = pd.to_datetime(df['timestamp'])
         df.set_index('datetime', inplace=True)
         
    # Merge left (manter granularidade do LOB)
    df = df.join(df_forex, how='left')
    df = df.join(df_macro, how='left', rsuffix='_macro') # Merge Macro Data
    
    df.fillna(method='ffill', inplace=True) # Preencher valores forex para todos ticks do dia e fds
    df.dropna(inplace=True) # Remover início sem dados
    
    # Adicionar Indicadores
    gen_tech = GeradorIndicadoresTecnicos()
    df = gen_tech.adicionar_todos_indicadores(df, coluna_preco='mid_price')
    
    # Validação
    if df.empty:
        logger.error("DataFrame vazio. Abortando.")
        return
        
    # Salvar dados processados para inspeção
    df.to_csv(os.path.join(ConfiguracaoGlobal.DIRETORIO_DADOS, "dados_treino_final.csv"), index=False)
    
    # 2. Inicializar Ambiente
    logger.info("Etapa 2: Inicialização do Ambiente")
    # Remover colunas não numéricas se houver (timestamp)
    cols_numericas = df.select_dtypes(include=[np.number]).columns
    df_env = df[cols_numericas]
    
    env = AmbienteMercadoFinanceiro(df_env)
    
    # 3. Inicializar Agente
    logger.info("Etapa 3: Inicialização do Agente (Transformer + PPO)")
    
    # Detectar dimensões
    input_dim = env.observation_space.shape[1] # Features por time step
    n_actions = env.action_space.n
    
    agente = AgentePPO(observation_space=env.observation_space.shape, action_space=n_actions)
    
    # ! IMPORTANTE: Substituir a política padrão (MLP) pela TransformerPolicy !
    agente.politica = TransformerPolicy(
        input_dim_time_series=input_dim,
        n_actions=n_actions
    ).to(ConfiguracaoGlobal.DISPOSITIVO)
    
    # Atualizar o otimizador para os novos parâmetros
    agente.optimizer = torch.optim.Adam(agente.politica.parameters(), lr=ConfiguracaoGlobal.TAXA_APRENDIZADO_ATOR)
    
    # 4. Loop de Treinamento
    logger.info("Etapa 4: Loop de Treinamento")
    
    total_episodes = 50 # Exemplo curto para teste, aumentar para 1000+
    best_reward = -float('inf')
    
    for episodio in range(1, total_episodes + 1):
        obs, info = env.reset()
        done = False
        episodio_reward = 0
        
        # Container do episódio (poderia ser o RolloutBuffer, aqui simplificado no loop)
        while not done:
            # PPO requer shape (batch, seq, feat)
            # Obs do env é (seq, feat), então dar unsqueeze(0)
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(ConfiguracaoGlobal.DISPOSITIVO)
            
            # Selecionar Ação
            # Nota: Nossa TransformerPolicy aceita (ts, nlp, macro). Passamos None para os opcionais por enquanto.
            acao, log_prob, _, valor = agente.politica.obter_acao_e_valor(obs_tensor)
            
            acao_int = acao.item()
            
            # Passo no Ambiente
            prox_obs, reward, done, _, info = env.step(acao_int)
            
            # Armazenar no buffer do PPO
            agente.armazenar_transicao(
                estado=obs_tensor.squeeze(0).cpu(), # Salva CPU para economizar VRAM
                acao=acao_int,
                log_prob=log_prob,
                recompensa=reward,
                done=done,
                valor=valor
            )
            
            episodio_reward += reward
            obs = prox_obs
            
        # Atualizar PPO ao fim do episódio (ou a cada N steps)
        agente.treinar()
        
        # Logging
        logger.info(f"Episódio {episodio}/{total_episodes} | Reward: {episodio_reward:.2f} | Saldo Final: {info['saldo']:.2f}")
        
        # Checkpoint
        if episodio_reward > best_reward:
            best_reward = episodio_reward
            agente.salvar_modelo("melhor_modelo_ppo.pth")
            logger.info(f"Novo recorde! Modelo salvo.")

    logger.info("Treinamento concluído.")

if __name__ == "__main__":
    treinar_modelo()
