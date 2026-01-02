# Multi-Agent Deep RL with Transformer-Based Feature Extraction

**Autor:** Luiz Tiago Wilcke  
**Versão:** 1.0.0

## Descrição do Super Modelo

Este projeto implementa um sistema de trading algorítmico de última geração, focado não na previsão direcional simples de preços, mas na aprendizagem de políticas ótimas de execução em mercados financeiros complexos.

O "coração" do modelo é uma arquitetura híbrida que combina:
1.  **Transformers (Encoder)** para extração robusta de features a partir de séries temporais ruidosas.
2.  **Reinforcement Learning (RL)** multi-agente (PPO/SAC) para tomada de decisão estratégica.
3.  **Deep Hedging** para gerenciamento de risco dinâmico e proteção de capital.

## Arquitetura Detalhada

### 1. Camada de Extração de Features (O "Ccérebro" Perceptivo)
Utilizamos uma arquitetura baseada em **Self-Attention** (semelhante ao GPT) adaptada para dados numéricos.
- **Mecanismo:** Identifica correlações não-lineares entre diferentes ativos e janelas temporais.
- **Foco:** Ignora ruído de microestrutura e foca em sinais institucionais de momentum e reversão à média.

### 2. Agente de Reinforcement Learning (O Executor)
O agente opera em um ambiente de mercado simulado com alta fidelidade.
- **Algoritmos:** PPO (Proximal Policy Optimization) ou SAC (Soft Actor-Critic).
- **Ações:** `Comprar`, `Vender`, `Manter`.
- **Recompensa:** Maximizar o **Sharpe Ratio** ajustado ao risco. O objetivo é consistência e baixa volatilidade, não apenas lucro absoluto.

### 3. Engenharia de Dados (Inputs de Elite)
O modelo consome uma variedade rica de dados para formar seu estado:
- **Microestrutura:** Dados de LOB (Limit Order Book) para medir pressão de liquidez.
- **Dados Alternativos:** Sentimento de notícias (NLP) e redes sociais.
- **Macroeconomia:** Taxas de juros, inflação, curvas de juros e indicadores de liquidez global.
- **Forex e Moedas:** Taxas de câmbio USD, CNY, RUB, BRL e **Cesta de Moedas** (Índice composto ponderado) para capturar fluxos globais de capital e hedge cambial.

### 4. Gerenciamento de Risco Integrado
Possui um módulo de **Deep Hedging** acoplado.
- Sempre que uma posição direcional é assumida, o sistema calcula a exposição ao risco sistêmico.
- Sugere automaticamente hedges em derivativos (futuros/opções) para minimizar o Drawdown máximo.

## Estrutura do Projeto

O projeto é modular, composto por mais de 30 módulos especializados:

- `config/`: Configurações globais e hiperparâmetros.
- `data/`: Processamento de LOB, NLP e dados macro.
- `models/feature_extraction/`: Camadas Transformer e Attention.
- `models/rl_agents/`: Implementações de PPO e SAC.
- `models/risk/`: Cálculos de Deep Hedging e métricas de risco.
- `environment/`: Ambiente Gym de simulação de mercado.
- `training/`: Loops de treinamento e backpropagation.
- `evaluation/`: Backtesting e métricas de performance.
- `utils/`: Ferramentas auxiliares e logging.

## Instalação

```bash
pip install -r requirements.txt
```

## Como Usar

1.  **Preparo dos Dados:**
    ```bash
    python data/data_loader_base.py
    ```
2.  **Treinamento:**
    ```bash
    python training/trainer.py
    ```
3.  **Backtesting:**
    ```bash
    python evaluation/backtester.py
    ```

## Licença

Este projeto é proprietário e desenvolvido por Luiz Tiago Wilcke.
