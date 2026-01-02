# utils/logger.py
# Autor: Luiz Tiago Wilcke
# Descrição: Módulo de logging customizado para o sistema.
# Permite registrar eventos em arquivo e no console com diferentes níveis de severidade.

import logging
import os
import sys
from datetime import datetime
from config.config import ConfiguracaoGlobal

class LoggerDoSistema:
    """
    Classe responsável por configurar e gerenciar o sistema de logs do projeto.
    Garante que todas as etapas críticas do pipeline sejam registradas.
    """
    
    _instancia = None
    
    def __new__(cls, *args, **kwargs):
        """Implementação do padrão Singleton para garantir um único logger."""
        if cls._instancia is None:
            cls._instancia = super(LoggerDoSistema, cls).__new__(cls)
            cls._instancia._inicializado = False
        return cls._instancia

    def __init__(self, nome_logger="SuperModeloFinanceiro"):
        if self._inicializado:
            return
            
        self.nome_logger = nome_logger
        self.logger = logging.getLogger(nome_logger)
        self.logger.setLevel(logging.DEBUG)
        
        # Formato do Log
        # [DATA HORA] [NIVEL] [MODULO] - MENSAGEM
        self.formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Configurar manipuladores (Handlers)
        self._configurar_handler_arquivo()
        self._configurar_handler_console()
        
        self._inicializado = True
        self.info("Sistema de Logging inicializado com sucesso.")

    def _configurar_handler_arquivo(self):
        """Configura o log para ser salvo em arquivo."""
        hoje = datetime.now().strftime("%Y-%m-%d")
        nome_arquivo = f"log_sistema_{hoje}.log"
        caminho_arquivo = os.path.join(ConfiguracaoGlobal.DIRETORIO_LOGS, nome_arquivo)
        
        try:
            file_handler = logging.FileHandler(caminho_arquivo, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(self.formatter)
            self.logger.addHandler(file_handler)
        except Exception as e:
            print(f"ERRO CRÍTICO: Não foi possível criar arquivo de log: {e}")

    def _configurar_handler_console(self):
        """Configura o log para ser exibido no console (stdout)."""
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO) # No console, mostra apenas INFO ou superior
        console_handler.setFormatter(self.formatter)
        self.logger.addHandler(console_handler)

    def debug(self, mensagem):
        """Registra mensagem de depuração (detalhes técnicos)."""
        self.logger.debug(mensagem)

    def info(self, mensagem):
        """Registra mensagem informativa (fluxo normal do sistema)."""
        self.logger.info(mensagem)

    def warning(self, mensagem):
        """Registra aviso (algo inesperado, mas não fatal)."""
        self.logger.warning(mensagem)

    def error(self, mensagem):
        """Registra erro (falha em uma operação)."""
        self.logger.error(mensagem)

    def critical(self, mensagem):
        """Registra erro crítico (falha que pode parar o sistema)."""
        self.logger.critical(mensagem)
        
    def log_treinamento(self, episodio, recompensa_total, loss_ator, loss_critico):
        """
        Método utilitário específico para logar métricas de treinamento.
        """
        msg = (
            f"EPISÓDIO: {episodio} | "
            f"RECOMPENSA: {recompensa_total:.4f} | "
            f"LOSS_ATOR: {loss_ator:.4f} | "
            f"LOSS_CRITICO: {loss_critico:.4f}"
        )
        self.logger.info(msg)

    def log_transacao(self, acao, preco, quantidade, saldo_atual):
        """
        Método utilitário para logar execuções de trade.
        """
        msg = (
            f"TRADE EXECUTADO: {acao} | "
            f"PREÇO: {preco:.2f} | "
            f"QTD: {quantidade} | "
            f"SALDO: {saldo_atual:.2f}"
        )
        self.logger.info(msg)

# Instância global para ser importada por outros módulos
logger = LoggerDoSistema()
