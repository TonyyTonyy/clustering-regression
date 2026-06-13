from __future__ import annotations

import argparse
from typing import Any

from src.inference import prever
from src.utils import banner, error, info, metric, step, success, warn


# Dominios validos das variaveis categoricas (enums)
OPCOES_SEX = [
    ("Masculino", "male"),
    ("Feminino", "female"),
]
OPCOES_SMOKER = [
    ("Nao fumante", "nao"),
    ("Fumante", "sim"),
]
OPCOES_REGION = [
    ("Nordeste (northeast)", "northeast"),
    ("Noroeste (northwest)", "northwest"),
    ("Sudeste (southeast)", "southeast"),
    ("Sudoeste (southwest)", "southwest"),
]

# Faixas de validacao para campos livres (numericos)
FAIXA_AGE = (0.0, 120.0)
FAIXA_BMI = (10.0, 80.0)
FAIXA_CHILDREN = (0, 20)


# Perfis de demonstracao (3 cenarios diferentes)
DEMOS: list[dict[str, Any]] = [
    {
        "label": "Jovem nao-fumante, sem filhos",
        "age": 25, "sex": "female", "bmi": 22.0,
        "children": 0, "smoker": "nao", "region": "southwest",
    },
    {
        "label": "Adulto fumante com filhos",
        "age": 40, "sex": "male", "bmi": 30.0,
        "children": 2, "smoker": "sim", "region": "northwest",
    },
    {
        "label": "Idoso obeso fumante",
        "age": 60, "sex": "male", "bmi": 35.0,
        "children": 1, "smoker": "sim", "region": "southeast",
    },
]


# Helpers de leitura validada
def _fmt_usd(v) -> str:
    return "N/A" if v is None else f"US$ {v:,.2f}"


def _ler_float(prompt: str, minimo: float, maximo: float) -> float:
    while True:
        raw = input(f"{prompt} [{minimo:g} a {maximo:g}]: ").strip().replace(",", ".")
        if not raw:
            error("Entrada vazia. Digite um numero.")
            continue
        try:
            v = float(raw)
        except ValueError:
            error(f"'{raw}' nao e um numero valido. Tente novamente.")
            continue
        if not (minimo <= v <= maximo):
            error(f"Valor fora do intervalo permitido [{minimo:g}, {maximo:g}].")
            continue
        return v


def _ler_int(prompt: str, minimo: int, maximo: int) -> int:
    while True:
        raw = input(f"{prompt} [{minimo} a {maximo}]: ").strip()
        if not raw:
            error("Entrada vazia. Digite um inteiro.")
            continue
        try:
            v = int(raw)
        except ValueError:
            error(f"'{raw}' nao e um inteiro valido. Tente novamente.")
            continue
        if not (minimo <= v <= maximo):
            error(f"Valor fora do intervalo permitido [{minimo}, {maximo}].")
            continue
        return v


def _ler_opcao(prompt: str, opcoes: list[tuple[str, str]]) -> str:
    print(f"{prompt}")
    for i, (lab, _) in enumerate(opcoes, 1):
        print(f"  [{i}] {lab}")
    while True:
        raw = input(f"Escolha uma opcao [1 a {len(opcoes)}]: ").strip()
        if not raw:
            error("Entrada vazia. Escolha um numero.")
            continue
        try:
            idx = int(raw)
        except ValueError:
            error(f"'{raw}' nao e um numero valido.")
            continue
        if not (1 <= idx <= len(opcoes)):
            error(f"Opcao fora do intervalo [1, {len(opcoes)}].")
            continue
        return opcoes[idx - 1][1]


def _ler_entrada_interativa() -> dict[str, Any]:
    info("Preencha os dados do segurado:")
    age = _ler_float("Idade (anos)", *FAIXA_AGE)
    sex = _ler_opcao("Sexo:", OPCOES_SEX)
    bmi = _ler_float("IMC (kg/m^2)", *FAIXA_BMI)
    children = _ler_int("Numero de filhos", *FAIXA_CHILDREN)
    smoker = _ler_opcao("Fumante?", OPCOES_SMOKER)
    region = _ler_opcao("Regiao (EUA):", OPCOES_REGION)
    return {
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }


# Execucao de uma predicao + exibicao formatada
def _executar_predicao(entrada: dict[str, Any], titulo: str) -> None:
    step(titulo)
    info(
        f"Entrada: age={entrada['age']}, sex={entrada['sex']}, "
        f"bmi={entrada['bmi']}, children={entrada['children']}, "
        f"smoker={entrada['smoker']}, region={entrada['region']}"
    )
    try:
        r = prever(
            entrada["age"], entrada["sex"], entrada["bmi"],
            entrada["children"], entrada["smoker"], entrada["region"],
        )
    except FileNotFoundError as e:
        error(str(e))
        return
    except ValueError as e:
        error(f"Entrada invalida: {e}")
        return

    metric("Cluster identificado", r["cluster"])
    metric("Modelo (cluster)", r["modelo_cluster"])
    metric("Custo previsto (cluster)", _fmt_usd(r["custo_previsto_cluster_usd"]))
    metric("Modelo (global)", r["modelo_global"])
    metric("Custo previsto (global)", _fmt_usd(r["custo_previsto_global_usd"]))


# Subfluxos
def _rodar_demos() -> None:
    banner(f"Demonstracao automatica ({len(DEMOS)} perfis)")
    for i, d in enumerate(DEMOS, 1):
        titulo = f"Demo {i}/{len(DEMOS)}: {d['label']}"
        entrada = {k: v for k, v in d.items() if k != "label"}
        _executar_predicao(entrada, titulo)


def _rodar_interativo() -> None:
    banner("Modo interativo")
    info("Preencha os campos. Use Ctrl+C para sair a qualquer momento.")
    n = 0
    while True:
        try:
            entrada = _ler_entrada_interativa()
        except (KeyboardInterrupt, EOFError):
            print()
            info("Entrada cancelada.")
            break
        n += 1
        _executar_predicao(entrada, f"Predicao interativa #{n}")
        try:
            cont = input("\nFazer outra predicao? [s/N]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if cont not in {"s", "sim", "y", "yes"}:
            break
    if n == 0:
        warn("Nenhuma predicao interativa executada.")
    else:
        success("Modo interativo encerrado.")


# CLI
def _construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Predicao de custo de seguro medico. "
            "Sem argumentos: roda 3 demos + modo interativo. "
            "Com --age/--sex/...: roda 1 predicao direta."
        )
    )
    # Modos
    p.add_argument("--demo", action="store_true",
                   help="Roda apenas as 3 predicoes de demonstracao e sai.")
    p.add_argument("--interativo", "-i", action="store_true",
                   help="Pula as demos e entra direto no modo interativo.")
    p.add_argument("--age", type=float, default=None)
    p.add_argument("--sex", type=str, default=None, choices=["male", "female"])
    p.add_argument("--bmi", type=float, default=None)
    p.add_argument("--children", type=int, default=None)
    p.add_argument("--smoker", type=str, default=None,
                   choices=["sim", "nao", "yes", "no"])
    p.add_argument("--region", type=str, default=None,
                   choices=["northeast", "northwest", "southeast", "southwest"])
    return p


def _modo_cli_direto(args: argparse.Namespace) -> bool:
    campos = (args.age, args.sex, args.bmi, args.children, args.smoker, args.region)
    return any(v is not None for v in campos)


def main() -> None:
    parser = _construir_parser()
    args = parser.parse_args()

    banner("Predicao Individual de Custo de Seguro")

    if _modo_cli_direto(args):
        faltando = [
            n for n, v in [
                ("age", args.age), ("sex", args.sex), ("bmi", args.bmi),
                ("children", args.children), ("smoker", args.smoker),
                ("region", args.region),
            ] if v is None
        ]
        if faltando:
            error(f"Faltam argumentos obrigatorios no modo CLI: {', '.join(faltando)}")
            return
        entrada = {
            "age": args.age, "sex": args.sex, "bmi": args.bmi,
            "children": args.children, "smoker": args.smoker, "region": args.region,
        }
        _executar_predicao(entrada, "Predicao via CLI")
        success("Predicao concluida.")
        return

    if args.demo and not args.interativo:
        _rodar_demos()
        success("Demos concluidas.")
        return

    if args.interativo and not args.demo:
        _rodar_interativo()
        return

    _rodar_demos()
    _rodar_interativo()
    success("Sessao encerrada.")


if __name__ == "__main__":
    main()
