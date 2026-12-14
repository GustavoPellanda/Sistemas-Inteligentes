"""As tarefas 1 a 4, agora aplicadas somente às vítimas encontradas na missão."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.clustering import FEATURES, PRINCIPAIS, carregar_modelos, inferir, numerar_clusters
from src.sequenciamento import AGENTES, Geometria, atribuir, tempera, validar_rotas, variantes


def planejar(raiz, encontradas):
    # O mapa completo fornece apenas os limites territoriais. As posições das vítimas,
    # os sinais e o custo de cada passo vêm exclusivamente da exploração.
    mapa = pd.read_csv(raiz / "dados/map.csv", usecols=["x_rel", "y_rel"])
    oeste, norte = mapa.min() - 0.5
    leste, sul = mapa.max() + 0.5

    def setor(x, y, crianca):
        if crianca:
            return 1 if x < (oeste + leste) / 2 else 2
        if x >= oeste + 2 * (leste - oeste) / 3:
            return 5
        return 3 if y < (norte + sul) / 2 else 4

    colunas = ["id", "x_rel", "y_rel", *FEATURES]
    dados = pd.DataFrame(encontradas.values(), columns=colunas).sort_values("id")
    if dados.empty:
        return dados.assign(tri=[], sobr=[], cluster=[]).set_index("id"), {i: [] for i in AGENTES}

    # Os IDs reais podem ter lacunas. A matriz de distâncias da T4 usa índices consecutivos.
    vitimas = inferir(dados.reset_index(drop=True), *carregar_modelos(raiz))
    entradas = StandardScaler().fit_transform(vitimas[PRINCIPAIS])
    with threadpool_limits(limits=1):
        modelo = KMeans(n_clusters=min(7, len(dados)), n_init=30, max_iter=500, random_state=42)
        vitimas["cluster"] = numerar_clusters(modelo.fit(entradas))

    geo = Geometria.do_quadro(vitimas)
    grupos, _, _ = atribuir(vitimas, geo, setor)
    rotas = {}
    for i, grupo in grupos.items():
        # A solução D da T4 atende vermelhas e amarelas na ida e verdes na volta.
        livre = geo.vizinho_proximo(grupo)
        inicial = geo.vizinho_proximo(grupo, fases=True)
        referencia = max(geo.trechos(livre).sum(), 1.0)
        rotas[i], *_ = tempera(geo, inicial, variantes()["D"], referencia, [71, i], 50_000)

    validar_rotas(vitimas, grupos, rotas)
    ids = {i: vitimas.loc[rota, "id"].tolist() for i, rota in rotas.items()}
    return vitimas.set_index("id"), ids
