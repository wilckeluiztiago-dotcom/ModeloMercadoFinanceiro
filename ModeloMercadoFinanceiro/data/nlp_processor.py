# data/nlp_processor.py
# Autor: Luiz Tiago Wilcke
# Descrição: Processador de Linguagem Natural (NLP) para análise de sentimento financeiro.
# Utiliza modelos baseados em Transformers (ex: BERT, FinBERT) para extrair sinais de textos.

import pandas as pd
import numpy as np
import torch
from typing import List, Dict, Any

from config.config import ConfiguracaoGlobal
from utils.logger import logger
from data.data_loader_base import CarregadorDadosBase

class ProcessadorNLP(CarregadorDadosBase):
    """
    Motor de NLP para ingestão e análise de dados textuais (Notícias, Tweets).
    Converte texto bruto em vetores de sentimento ou embeddings.
    """

    def __init__(self, caminho_arquivo: str = ConfiguracaoGlobal.CAMINHO_DADOS_NOTICIAS, usar_modelo_real: bool = False):
        super().__init__(caminho_arquivo)
        self.usar_modelo_real = usar_modelo_real
        self.tokenizer = None
        self.modelo = None
        
        if self.usar_modelo_real:
            self._carregar_modelo_nlp()
    
    def _carregar_modelo_nlp(self):
        """
        Carrega o modelo e tokenizador (ex: FinBERT) da biblioteca HuggingFace.
        """
        logger.info("Carregando modelo de NLP (FinBERT)...")
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.modelo = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(ConfiguracaoGlobal.DISPOSITIVO)
            logger.info("Modelo NLP carregado com sucesso.")
        except ImportError:
            logger.error("Biblioteca 'transformers' não instalada ou erro ao carregar modelo.")
            self.usar_modelo_real = False
        except Exception as e:
            logger.error(f"Erro ao carregar modelo NLP: {e}")
            self.usar_modelo_real = False

    def carregar_dados(self) -> pd.DataFrame:
        """
        Carrega dataset de notícias.
        Formato esperado: CSV com colunas ['timestamp', 'headline', 'source'].
        """
        if self.caminho_arquivo and os.path.exists(self.caminho_arquivo):
            self.dados_brutos = pd.read_csv(self.caminho_arquivo)
        else:
            logger.warning("Arquivo de notícias não encontrado. Gerando dados de teste.")
            self.dados_brutos = self._gerar_noticias_sinteticas()
            
        return self.dados_brutos

    def _gerar_noticias_sinteticas(self, n: int = 100) -> pd.DataFrame:
        """
        Cera exemplos de manchetes para teste.
        """
        manchetes = [
            "Empresa X reporta lucro recorde no trimestre.",
            "Mercados caem devido a temores de inflação.",
            "Banco Central anuncia aumento da taxa de juros.",
            "Nova tecnologia promete revolucionar o setor de energia.",
            "Crise geopolítica afeta preço do petróleo."
        ]
        
        dados = {
            'timestamp': pd.date_range(start='2024-01-01', periods=n, freq='1H'),
            'headline': np.random.choice(manchetes, n),
            'source': 'Bloomberg_Simulada'
        }
        return pd.DataFrame(dados)

    def analisar_sentimento(self, texto: str) -> Dict[str, float]:
        """
        Analisa o sentimento de um único texto.
        Retorna: {'negativo': float, 'neutro': float, 'positivo': float}
        """
        if not self.usar_modelo_real or self.modelo is None:
            # Simulação baseada em palavras-chave simples
            texto_lower = texto.lower()
            if "lucro" in texto_lower or "revolucionar" in texto_lower:
                return {'negativo': 0.05, 'neutro': 0.15, 'positivo': 0.8}
            elif "caem" in texto_lower or "crise" in texto_lower:
                return {'negativo': 0.8, 'neutro': 0.15, 'positivo': 0.05}
            else:
                return {'negativo': 0.1, 'neutro': 0.8, 'positivo': 0.1}
        
        # Inferência com Modelo Real
        inputs = self.tokenizer(texto, return_tensors="pt", padding=True, truncation=True, max_length=512).to(ConfiguracaoGlobal.DISPOSITIVO)
        with torch.no_grad():
            outputs = self.modelo(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            probs = probs.cpu().numpy()[0]
            
        return {
            'positivo': float(probs[0]),
            'negativo': float(probs[1]),
            'neutro': float(probs[2])
        }

    def preprocessar(self)-> pd.DataFrame:
        """
        Processa todo o DataFrame de notícias e adiciona colunas de pontuação de sentimento.
        """
        if self.dados_brutos is None:
            self.carregar_dados()
            
        df = self.dados_brutos.copy()
        logger.info(f"Analisando sentimento de {len(df)} manchetes...")
        
        sentimentos = []
        for texto in df['headline']:
            sentimentos.append(self.analisar_sentimento(texto))
            
        sentimento_df = pd.DataFrame(sentimentos)
        
        # Calcula um 'score' consolidado: Positivo - Negativo
        sentimento_df['sentimento_score'] = sentimento_df['positivo'] - sentimento_df['negativo']
        
        df = pd.concat([df, sentimento_df], axis=1)
        self.dados_processados = df
        
        return self.dados_processados

if __name__ == "__main__":
    nlp = ProcessadorNLP()
    df_sent = nlp.preprocessar()
    print(df_sent.head())
