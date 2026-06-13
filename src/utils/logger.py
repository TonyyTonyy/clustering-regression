from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Iterable

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
GRAY = "\033[90m"


def _enable_ansi_on_windows() -> None:
    """Habilita processamento de sequencias ANSI em consoles Windows."""
    if os.name != "nt":
        return
    try:
        os.system("")
    except Exception:
        pass


_enable_ansi_on_windows()

_USE_COLOR = sys.stdout.isatty()


def _c(text: str, color: str) -> str:
    return f"{color}{text}{RESET}" if _USE_COLOR else text


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")

def _log(level: str, color: str, msg: str) -> None:
    ts = _c(f"[{_timestamp()}]", GRAY)
    tag = _c(f"{level:<7}", color)
    print(f"{ts} {tag} {msg}", flush=True)


def info(msg: str) -> None:
    """Mensagem informativa (azul ciano)."""
    _log("INFO", CYAN, msg)


def success(msg: str) -> None:
    """Mensagem de sucesso (verde)."""
    _log("OK", GREEN, msg)


def warn(msg: str) -> None:
    """Aviso (amarelo)."""
    _log("WARN", YELLOW, msg)


def error(msg: str) -> None:
    """Erro (vermelho)."""
    _log("ERROR", RED, msg)


def metric(nome: str, valor) -> None:
    """Loga uma metrica destacando o valor."""
    if isinstance(valor, float):
        valor_fmt = f"{valor:.4f}"
    else:
        valor_fmt = str(valor)
    valor_color = _c(valor_fmt, BOLD)
    _log("METRIC", BLUE, f"{nome}: {valor_color}")


def step(titulo: str) -> None:
    """Cabecalho de etapa do pipeline."""
    seta = _c("==>", GRAY + BOLD)
    txt = _c(titulo, BOLD)
    print(f"\n{seta} {txt}", flush=True)


def banner(texto: str) -> None:
    """Caixa decorativa para titulos importantes."""
    largura = max(60, len(texto) + 8)
    borda = "+" + "-" * (largura - 2) + "+"
    meio = "|" + texto.center(largura - 2) + "|"
    print()
    print(_c(borda, GRAY))
    print(_c(meio, GRAY + BOLD))
    print(_c(borda, GRAY))


def table_header(cols: Iterable[str], widths: Iterable[int]) -> None:
    """Imprime cabecalho de uma tabela simples."""
    cols = list(cols)
    widths = list(widths)
    linha = " | ".join(c.ljust(w) for c, w in zip(cols, widths))
    sep = "-+-".join("-" * w for w in widths)
    print(_c(linha, BOLD))
    print(_c(sep, DIM))


def table_row(vals: Iterable, widths: Iterable[int]) -> None:
    """Imprime uma linha de uma tabela simples."""
    vals = [str(v) for v in vals]
    widths = list(widths)
    print(" | ".join(v.ljust(w) for v, w in zip(vals, widths)))
