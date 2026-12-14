"""Exploração cooperativa e execução das rotas pelo VictSim3."""

from heapq import heappop, heappush
from math import atan2, cos, inf, tau

from vs.abstract_agent import AbstAgent
from vs.constants import VS

BASE = (0, 0)  # Coordenadas relativas. O eixo y cresce para baixo.
DIRECOES = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
EPS = 1e-7


def passo(a, b):
    return 1.5 if a[0] != b[0] and a[1] != b[1] else 1.0


def astar(mapa, inicio, fim):
    """Devolve o custo e as células a percorrer, sem incluir a origem."""
    minimo = min(mapa.values())

    def h(p):
        dx, dy = abs(p[0] - fim[0]), abs(p[1] - fim[1])
        # Distância octil no terreno mais barato já percorrido.
        return minimo * (max(dx, dy) + 0.5 * min(dx, dy))

    fila = [(h(inicio), 0, inicio)]
    custo, pai = {inicio: 0}, {}
    while fila:
        _, g, p = heappop(fila)
        if g > custo[p]:
            continue
        if p == fim:
            caminho = []
            while p != inicio:
                caminho.append(p)
                p = pai[p]
            return g, caminho[::-1]

        for dx, dy in DIRECOES:
            q = p[0] + dx, p[1] + dy
            if q not in mapa:
                continue
            novo = g + passo(p, q) * mapa[q]  # Paga-se pela célula de chegada.
            if novo < custo.get(q, inf):
                custo[q], pai[q] = novo, p
                heappush(fila, (novo + h(q), novo, q))
    raise ValueError(f"Sem caminho conhecido entre {inicio} e {fim}")


class Agente(AbstAgent):
    """Cada avanço do gerador executa uma única ação no ciclo do simulador."""

    def __init__(self, env, cfg, numero, mapa):
        super().__init__(env, cfg)
        self.numero = numero
        self.mapa = mapa
        self.pos = BASE
        self.eventos = []
        self.registrar("base")

    def deliberate(self):
        return next(self.acoes, False)

    def registrar(self, acao, vitima=None):
        self.eventos.append((self.NAME, len(self.eventos), round(self.TLIM - self.get_rtime(), 6),
                             *self.pos, acao, vitima))

    def andar(self, destino, acao):
        antes = self.get_rtime()
        x, y = self.pos
        if self.walk(destino[0] - x, destino[1] - y) != VS.EXECUTED:
            raise RuntimeError(f"{self.NAME} não conseguiu chegar a {destino}")
        # A diferença no relógio revela a dificuldade do terreno sem consultar o ambiente.
        gasto = antes - self.get_rtime()
        self.mapa[destino] = round(gasto / passo(self.pos, destino), 8)
        self.pos = destino
        self.registrar(acao)
        return True

    def explorar(self, encontradas, concluir):
        pilha = []
        direcao = tau * (self.numero - 1) / 5
        reserva = 0.0
        while True:
            vid = self.check_for_victim()
            tempo_para_ler = self.get_rtime() > reserva + self.COST_READ + EPS
            if vid != VS.NO_VICTIM and vid not in encontradas and tempo_para_ler:
                # O primeiro campo de sinais começa em 1. O ID do simulador começa em 0.
                sinais = self.read_vital_signals()
                encontradas[vid] = [vid, *self.pos, *sinais[1:11]]
                self.registrar("leitura", vid)
                yield True

            # DFS online. Cada agente prefere um setor angular e consulta a vizinhança
            # a cada visita. Uma célula já aberta por um colega sai da lista de opções.
            x, y = self.pos
            livres = [(x + dx, y + dy) for (dx, dy), estado in
                      zip(DIRECOES, self.check_walls_and_lim()) if estado == VS.CLEAR]
            novas = [p for p in livres if p not in self.mapa]
            if novas:
                destino = max(novas, key=lambda p: cos(atan2(p[1], p[0]) - direcao))
                pilha.append(self.pos)
                acao = "avanço"
            elif pilha:
                destino = pilha.pop()
                acao = "recuo"
            else:
                break

            # Para entrar numa célula nova, reservar a pior dificuldade do enunciado
            # mais a volta ao ponto atual. Quando a margem diminui, buscar um atalho.
            ida = passo(self.pos, destino) * self.mapa.get(destino, 3)
            volta = passo(self.pos, destino) * self.mapa[self.pos]
            if self.get_rtime() <= ida + volta + reserva + self.COST_READ + EPS:
                reserva, caminho = astar(self.mapa, self.pos, BASE)
                if self.get_rtime() <= ida + volta + reserva + self.COST_READ + EPS:
                    for p in caminho:
                        yield self.andar(p, "retorno")
                    break
            reserva += volta
            yield self.andar(destino, acao)
        concluir()

    def socorrer(self, vitimas, rota):
        retorno = []
        for vid in rota:
            destino = tuple(vitimas.loc[vid, ["x_rel", "y_rel"]].astype(int))
            ida, caminho = astar(self.mapa, self.pos, destino)
            volta, para_base = astar(self.mapa, destino, BASE)
            # Só aceitar a próxima visita se ainda for possível entregar o kit e voltar.
            if ida + self.COST_FIRST_AID + volta + EPS > self.get_rtime():
                break
            for p in caminho:
                yield self.andar(p, "socorro")
            if self.check_for_victim() != vid or self.first_aid() is not True:
                raise RuntimeError(f"Falha ao entregar o kit à vítima {vid}")
            self.registrar("kit", vid)
            retorno = para_base
            yield True
        for p in retorno:
            yield self.andar(p, "retorno")
