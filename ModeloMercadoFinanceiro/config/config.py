# config/config.py
# Autor: Luiz Tiago Wilcke
# Descrição: Arquivo central de configuração para o Super Modelo de RL.
# Este módulo define todas as constantes globais, hiperparâmetros de treinamento,
# configurações de ambiente e parâmetros de engenharia de dados.

import os
import torch

class ConfiguracaoGlobal:
    """
    Classe estática que contém todas as configurações do sistema.
    Utiliza variáveis em português conforme solicitado.
    """

    # -------------------------------------------------------------------------
    # Informações do Projeto
    # -------------------------------------------------------------------------
    NOME_PROJETO = "ModeloMercadoFinanceiro_RL_Transformer"
    AUTOR = "Luiz Tiago Wilcke"
    VERSAO = "1.0.0"
    DESCRICAO = "Multi-Agent Deep RL with Transformer-Based Feature Extraction"

    # -------------------------------------------------------------------------
    # Configurações de Hardware e Sistema
    # -------------------------------------------------------------------------
    # Dispositivo de processamento (GPU se disponível, caso contrário CPU)
    DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Número de threads para carregamento de dados
    NUMERO_WORKERS_DATALOADER = 4
    
    # Semente aleatória para reprodutibilidade
    SEMENTE_ALEATORIA = 42

    # -------------------------------------------------------------------------
    # Caminhos de Diretórios (Paths)
    # -------------------------------------------------------------------------
    DIRETORIO_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DIRETORIO_DADOS = os.path.join(DIRETORIO_RAIZ, "data")
    DIRETORIO_MODELOS = os.path.join(DIRETORIO_RAIZ, "models")
    DIRETORIO_LOGS = os.path.join(DIRETORIO_RAIZ, "logs")
    DIRETORIO_CHECKPOINTS = os.path.join(DIRETORIO_RAIZ, "checkpoints")
    DIRETORIO_RESULTADOS = os.path.join(DIRETORIO_RAIZ, "results")

    # Arquivos de dados específicos
    CAMINHO_DADOS_LOB = os.path.join(DIRETORIO_DADOS, "lob_data.csv")
    CAMINHO_DADOS_MACRO = os.path.join(DIRETORIO_DADOS, "macro_data.csv")
    CAMINHO_DADOS_NOTICIAS = os.path.join(DIRETORIO_DADOS, "news_data.csv")

    # -------------------------------------------------------------------------
    # Parâmetros de Engenharia de Dados (Inputs)
    # -------------------------------------------------------------------------
    # Janela temporal para o Transformer (lookback window)
    TAMANHO_JANELA_TEMPORAL = 60  # ex: 60 minutos ou 60 ticks
    
    # Lista de ativos a serem monitorados
    ATIVOS_ALVO = ["BTC-USD", "ETH-USD", "SPY", "QQQ"]
    
    # Níveis de profundidade do Limit Order Book (LOB) a serem considerados
    NIVEIS_LOB = 10
    
    # Indicadores Técnicos a serem gerados
    INDICADORES_TECNICOS = [
        "RSI", "MACD", "Bollinger_Bands", "ATR", "OBV", "VWAP", 
        "SMA_20", "SMA_50", "SMA_200", "EMA_20"
    ]
    
    # Normalização
    TIPO_NORMALIZACAO = "min_max" # ou "z_score"

    # -------------------------------------------------------------------------
    # Hiperparâmetros da Arquitetura Transformer (Encoder)
    # -------------------------------------------------------------------------
    # Dimensão do modelo (d_model)
    DIMENSAO_MODELO_TRANSFORMER = 128
    
    # Número de cabeças de atenção (n_heads)
    NUMERO_CABECAS_ATENCAO = 4
    
    # Número de camadas do encoder
    NUMERO_CAMADAS_ENCODER = 3
    
    # Dimensão da rede feed-forward interna (dim_feedforward)
    DIMENSAO_FEEDFORWARD = 512
    
    # Taxa de Dropout
    DROPOUT_TRANSFORMER = 0.1

    # -------------------------------------------------------------------------
    # Hiperparâmetros dos Agentes de Reinforcement Learning (RL)
    # -------------------------------------------------------------------------
    # Algoritmo Escolhido (PPO ou SAC)
    ALGORITMO_RL = "PPO" 
    
    # Espaço de Ação
    ACOES_POSSIVEIS = {
        0: "COMPRAR",
        1: "VENDER",
        2: "MANTER"
    }
    NUMERO_ACOES = len(ACOES_POSSIVEIS)
    
    # Parâmetros de Treinamento RL
    TAXA_APRENDIZADO_ATOR = 3e-4
    TAXA_APRENDIZADO_CRITICO = 1e-3
    FATOR_DESCONTO_GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPSILON = 0.2
    ENTROPIA_COEF = 0.01
    
    # Passos por episódio
    TOTAL_STEPS_TREINAMENTO = 1_000_000
    PASSOS_POR_EPISODIO = 1000

    # -------------------------------------------------------------------------
    # Gerenciamento de Risco e Recompensas
    # -------------------------------------------------------------------------
    # Taxa livre de risco para cálculo de Sharpe (anualizada)
    RISK_FREE_RATE = 0.02 
    
    # Custo de Transação estimado (porcentagem por trade)
    CUSTO_TRANSACAO = 0.001 # 0.1%
    
    # Fator de penalidade por risco (Drawdown)
    FATOR_PENALIDADE_RISCO = 1.5
    
    # Deep Hedging
    ATIVACAO_DEEP_HEDGING = True
    INSTRUMENTOS_HEDGE = ["PUT_OPTIONS", "INVERSE_ETFS"]

    @staticmethod
    def criar_diretorios_se_nao_existirem():
        """
        Verifica se os diretórios de dados, logs e modelos existem.
        Se não existirem, cria-os automaticamente.
        """
        diretorios = [
            ConfiguracaoGlobal.DIRETORIO_DADOS,
            ConfiguracaoGlobal.DIRETORIO_MODELOS,
            ConfiguracaoGlobal.DIRETORIO_LOGS,
            ConfiguracaoGlobal.DIRETORIO_CHECKPOINTS,
            ConfiguracaoGlobal.DIRETORIO_RESULTADOS
        ]
        
        for diretorio in diretorios:
            if not os.path.exists(diretorio):
                try:
                    os.makedirs(diretorio)
                    print(f"[CONFIG] Diretório criado: {diretorio}")
                except OSError as e:
                    print(f"[ERRO] Falha ao criar diretório {diretorio}: {e}")

    @staticmethod
    def exibir_configuracao():
        """
        Imprime no console as configurações atuais carregadas.
        Útil para debug e verificação antes do treinamento.
        """
        print("="*60)
        print(f"CONFIGURAÇÃO ATUAL - {ConfiguracaoGlobal.NOME_PROJETO}")
        print("="*60)
        print(f"Autor: {ConfiguracaoGlobal.AUTOR}")
        print(f"Dispositivo: {ConfiguracaoGlobal.DISPOSITIVO}")
        print("-" * 30)
        print("Parâmetros do Modelo:")
        print(f"  - Janela Temporal: {ConfiguracaoGlobal.TAMANHO_JANELA_TEMPORAL}")
        print(f"  - Dimensão Transformer: {ConfiguracaoGlobal.DIMENSAO_MODELO_TRANSFORMER}")
        print(f"  - Algoritmo RL: {ConfiguracaoGlobal.ALGORITMO_RL}")
        print("-" * 30)
        print("Gerenciamento de Risco:")
        print(f"  - Deep Hedging Ativo: {ConfiguracaoGlobal.ATIVACAO_DEEP_HEDGING}")
        print(f"  - Custo Transação: {ConfiguracaoGlobal.CUSTO_TRANSACAO}")
        print("="*60)

# Inicialização automática de diretórios ao importar o módulo
ConfiguracaoGlobal.criar_diretorios_se_nao_existirem()
