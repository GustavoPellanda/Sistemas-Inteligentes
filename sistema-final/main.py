"""Execute na raiz do repositório com python sistema-final/main.py."""

import argparse
import os
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
LIMITES = {"relaxada": (4000, 2000), "restrita": (400, 200)}
CORES = [(0, 106, 176), (212, 91, 12), (0, 142, 111), (146, 70, 171), (195, 36, 83)]


def exportar(pasta, env, agentes, vitimas, rotas):
    """Os rótulos do simulador entram apenas nesta avaliação, após o fim da missão."""
    pasta.mkdir(parents=True, exist_ok=True)
    colunas = ["agente", "ciclo", "tempo", "x", "y", "acao", "id"]
    eventos = pd.DataFrame([e for a in agentes for e in a.eventos], columns=colunas)
    eventos["id"] = eventos.id.astype("Int64")

    for acao, registros in [("leitura", env.found), ("kit", env.saved)]:
        ids = eventos.loc[eventos.acao == acao, "id"]
        confirmados = [i for i, agentes_na_celula in enumerate(registros) if agentes_na_celula]
        if sorted(ids) != confirmados:
            raise ValueError(f"Divergência com o VictSim3 em {acao}")

    # O histórico público descreve o deslocamento. Os sinais vitais ficam em memória.
    eventos.drop(columns="id").to_csv(pasta / "passos.csv", index=False)
    metricas = []
    for nome, grupo in eventos.groupby("agente"):
        ids = grupo.id.dropna().tolist()
        classes = [env.tri[i] for i in ids]
        contagens = {cor: classes.count(k) for k, cor in enumerate(["VD", "AM", "VM", "PR"])}
        linha = dict(agente=nome, **contagens, total=len(ids), tempo=grupo.tempo.max())
        if nome.startswith("SOC"):
            plano = rotas[int(nome[-1])]
            if ids != plano[:len(ids)]:
                raise ValueError(f"{nome} divergiu da sequência planejada")
            prob = pd.Series([env.sobr[i] for i in ids], dtype=float)
            linha.update(plano=len(plano), custo_A_estrela=linha["tempo"] - len(ids),
                         sobr=prob.mean(), sigma=prob.std(ddof=0))
        metricas.append(linha)
    pd.DataFrame(metricas).to_csv(pasta / "metricas.csv", index=False)

    # Quantas vítimas de cada classe real a rede colocou em cada classe prevista?
    cores = ["VD", "AM", "VM", "PR"]
    matriz = pd.DataFrame(0, index=cores, columns=cores)
    for vid, prevista in vitimas.tri.items():
        matriz.iloc[env.tri[vid], prevista] += 1
    matriz.to_csv(pasta / "triagem.csv", index_label="real")

    for i, rota in rotas.items():
        destino = pasta / f"agente_{i}"
        destino.mkdir(exist_ok=True)
        # A rota preserva a ordem entre clusters. Cada arquivo menor guarda a subsequência.
        arquivos = {"rota": rota}
        for k, grupo in vitimas.loc[rota].groupby("cluster"):
            arquivos[f"cluster_{k}"] = grupo.index
        # Um novo plano pode deslocar um agrupamento para outro agente.
        for anterior in destino.glob("cluster_[1-7].txt"):
            if anterior.stem not in arquivos:
                anterior.unlink()
        for nome, ids in arquivos.items():
            (destino / f"{nome}.txt").write_text("".join(f"{vid}\n" for vid in ids))
    print(f"{pasta.name}: {len(vitimas)} encontradas, {eventos.acao.eq('kit').sum()} socorridas.")


def executar(nome, sim, janela):
    from vs.constants import VS
    from vs.environment import Env
    from agentes import Agente, BASE
    from planejar import planejar

    # Três é o limite superior inicial para reentrar na base, até medir o custo real.
    mapa, encontradas = {BASE: 3.0}, {}
    exploradores, socorristas = [], []
    pendentes = 5

    # O último explorador a voltar abre a fase de socorro no ciclo seguinte.
    def concluir():
        nonlocal pendentes, vitimas, rotas
        pendentes -= 1
        if pendentes == 0:
            vitimas, rotas = planejar(RAIZ, encontradas)
            for agente in socorristas:
                agente.acoes = agente.socorrer(vitimas, rotas[agente.numero])
                agente.set_state(VS.ACTIVE)

    vitimas = rotas = None
    with TemporaryDirectory() as tmp:
        # O leitor do VictSim3 exige "30,40", mas o arquivo oficial contém "30, 40".
        # Corrigir apenas o espaço em uma cópia temporária, preservando o cenário.
        cenario = sim / "datasets/env/75x75_410v"
        for arquivo in ("env_obst.txt", "env_victims.txt"):
            copyfile(cenario / arquivo, Path(tmp) / arquivo)
        cfg = (cenario / "env_config.txt").read_text().replace(", ", ",")
        (Path(tmp) / "env_config.txt").write_text(cfg)
        env = Env(sim / "datasets/vict/410v", tmp)

        # Mesmo custo das ações do exemplo do professor. Só mudam os limites de tempo.
        exp, soc = LIMITES[nome]
        for tipo, limite, equipe in [("SOC", soc, socorristas), ("EXP", exp, exploradores)]:
            for i, cor in enumerate(CORES, 1):
                cfg = Path(tmp) / f"{tipo}_{i}.txt"
                cfg.write_text(f"NAME {tipo}_{i}\nCOLOR {cor}\nTRACE_COLOR {cor}\nTLIM {limite}\n"
                               "COST_LINE 1.0\nCOST_DIAG 1.5\nCOST_READ 2.0\nCOST_FIRST_AID 1.0\n")
                equipe.append(Agente(env, cfg, i, mapa))

        for agente in exploradores:
            agente.acoes = agente.explorar(encontradas, concluir)
            agente.set_state(VS.ACTIVE)

        if janela:
            env.run()
        else:
            # O motor e as ações continuam sendo os do VictSim3. Em lote, dispensamos
            # a pintura da janela a cada ciclo e a espera por Enter ao final.
            with patch.object(env, "_Env__draw", lambda: None), patch("builtins.input", return_value=""):
                env.run()

    agentes = exploradores + socorristas
    if any(a.get_state() != VS.ENDED or a.pos != BASE for a in agentes):
        raise RuntimeError("Missão interrompida ou agente fora da base. Resultados não atualizados.")
    exportar(RAIZ / "resultados/sistema-final" / nome, env, agentes, vitimas, rotas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Missão de busca e socorro do VictSim3")
    parser.add_argument("--sim", type=Path, default=RAIZ.parent / "VictSim3")
    parser.add_argument("--config", choices=LIMITES, help="Por padrão, executa as duas configurações")
    parser.add_argument("--janela", action="store_true", help="Mostrar a animação nativa do simulador")
    args = parser.parse_args()
    if not (args.sim / "vs/environment.py").is_file():
        parser.error("Informe a raiz do VictSim3 com --sim. Veja as instruções no README.")
    sys.path[:0] = [str(RAIZ), str(args.sim.resolve())]
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    if not args.janela:
        os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    for nome in [args.config] if args.config else LIMITES:
        executar(nome, args.sim, args.janela)
