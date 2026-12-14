# Sistemas Inteligentes — UTFPR Curitiba

Este repositório reúne as resoluções das tarefas da matéria **Sistemas Inteligentes**, do curso de **Bacharelado em Sistemas de Informação** da **UTFPR - Curitiba**.

Em um cenário de acidente simulado, 410 vítimas estão espalhadas por um mapa. O objetivo do projeto foi desenvolver uma estratégia para que uma equipe de agentes autônomos conseguisse localizar essas pessoas, definir uma ordem de atendimento e prestar socorro dentro de um limite de tempo.

Dividi a missão em duas etapas. Primeiro, cinco exploradores percorrem o ambiente e coletam os sinais vitais das vítimas. A partir desses dados, utilizei duas redes neurais para estimar a classificação de risco e a probabilidade de sobrevivência de cada uma. Com essas informações, distribuí os atendimentos entre cinco socorristas e otimizei suas rotas, levando em conta a prioridade de atendimento e o retorno à base.

Na simulação com mais tempo, os agentes **localizaram as 410 vítimas e entregaram 315 kits de socorro**. Com um décimo do tempo, localizaram 65 e atenderam 30. Nas duas execuções, os dez agentes voltaram à base. O [quinto notebook](05%20-%20Projeto%20Final.ipynb) mostra os trajetos e em que ponto cada socorrista encerrou o atendimento.

## Etapas do projeto

- [01 - Classificador.ipynb](01%20-%20Classificador.ipynb): classificação da triagem START (`tri`) com CART e MLP.
- [02 - Regressor.ipynb](02%20-%20Regressor.ipynb): estimativa da probabilidade de sobrevivência (`sobr`) com CART e MLP.
- [03 - Clustering.ipynb](03%20-%20Clustering.ipynb): agrupamento das 410 vítimas do mapa com K-Means, reutilizando as MLPs anteriores para inferir `tri` e `sobr`.
- [04 - Sequenciamento.ipynb](04%20-%20Sequenciamento.ipynb): atribuição dos agrupamentos a cinco socorristas e busca de uma ordem de atendimento por Têmpera Simulada.
- [05 - Projeto Final.ipynb](05%20-%20Projeto%20Final.ipynb): exploração com DFS online, execução das rotas com A* no VictSim3 e comparação das duas configurações de tempo.

## Organização

```text
01 - Classificador.ipynb
02 - Regressor.ipynb
03 - Clustering.ipynb
04 - Sequenciamento.ipynb
05 - Projeto Final.ipynb
sistema-final/         # Exploração, planejamento e execução no VictSim3
dados/
  treino/              # Datasets das duas tarefas
  teste/               # Dataset fornecido pelo professor
  map.csv              # Mapa original do cenário 75×75 com 410 vítimas
docs/
  enunciados/          # Enunciados das tarefas
  relatorios/          # Relatórios finais em PDF
resultados/
  regressao/           # Gráficos real × predito
  clustering/          # Figuras finais e cluster_*.txt
  sequenciamento/      # Rotas, atribuição e métricas geradas pelo quarto notebook
  sistema-final/       # Passos, vítimas e rotas de cada configuração
modelos/
  classificador/       # CART e pipeline da MLP com scaler
  regressor/           # CART, MLP e scaler separado
src/                   # Geração de dados, clustering e sequenciamento
requirements.txt
```

Os relatórios finais estão disponíveis em [Classificador](docs/relatorios/Relatorio_Classificador.pdf), [Regressor](docs/relatorios/Relatorio_Regressor.pdf), [Clustering](docs/relatorios/Relatorio_Clustering.pdf), [Sequenciamento](docs/relatorios/Relatorio_Sequenciamento.pdf) e [Projeto Final](docs/relatorios/Relatorio_Projeto_Final.pdf). Os gráficos da regressão ficam em [resultados/regressao/](resultados/regressao/) e as entregas de agrupamento em [resultados/clustering/](resultados/clustering/). Dados, modelos, gráficos e relatórios das entregas são versionados; o ambiente virtual e os caches são ignorados.

## Ambiente e execução das tarefas 1 a 4

Use Python 3.12 e instale as dependências:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Abra os notebooks em um editor com suporte a Jupyter, selecione o Python da `.venv`, reinicie o kernel e execute as células em ordem, com a raiz do repositório como diretório de trabalho. As versões das dependências correspondem ao ambiente usado nos experimentos.

Para a Tarefa 3, basta executar o terceiro notebook: os modelos treinados já estão em `modelos/`. Ele regenera métricas, figuras e arquivos `cluster_*.txt` (um ID por linha), sem repetir os treinamentos anteriores. Também é possível executá-lo pelo terminal:

```bash
jupyter execute --inplace "03 - Clustering.ipynb"
```

Nas tabelas de clustering, **SSE = √inércia** segue a menção à raiz quadrada no enunciado. Os DataFrames distinguem essa medida, a inércia (SSE convencional) e o RMSE; a escolha de K usa os resultados no mesmo espaço e escala. A visualização final distingue o cluster pelo contorno da célula e a classe `tri` pela cor do círculo, com obstáculos e base.

A visualização em Matplotlib utiliza o mapa e as predições. O [programa de referência do VictSim3](https://github.com/tacla/VictSim3/blob/main/data_vis_and_stats/plot_clusters_and_sequencing.py) também exige configuração do cenário, ground truth e Pygame para a execução completa. Seu leitor seleciona qualquer arquivo iniciado por `cluster`; por isso, a imagem se chama `agrupamentos_grid.png`, preservando a leitura dos arquivos `cluster_*.txt` na mesma pasta.

O teste cego fica em `dados/teste/data.csv` e participa somente da avaliação final. A execução direta de `src/gerar_dados_vitimas.py` grava experimentos avulsos em `dados/gerados/1300v/`; os notebooks configuram seus próprios arquivos de treinamento.

Para a Tarefa 4, execute o quarto notebook a partir da raiz com o mesmo ambiente. Ele usa as MLPs salvas e os IDs dos agrupamentos existentes. As células finais executam a busca com cinco sementes e gravam as saídas em `resultados/sequenciamento/`. Cada pasta `sequencias_por_agente/agente_i/` contém a rota completa e os arquivos `cluster_j.txt` com os IDs atendidos daquele agrupamento, na ordem de visita.

## Como executar o projeto final

Para consultar os testes, abra o [notebook 05](05%20-%20Projeto%20Final.ipynb) ou o [relatório](docs/relatorios/Relatorio_Projeto_Final.pdf). O notebook usa os arquivos de [resultados/sistema-final/](resultados/sistema-final/) e tem uma reprodução opcional dos trajetos na última célula. Para ver os mapas já publicados, não é preciso instalar o simulador.

Para repetir a missão do [enunciado da Tarefa 5](docs/enunciados/T05_Projeto_Final.pdf), use o ambiente Python 3.12 descrito acima. Na raiz deste repositório, com a `.venv` ativa, instale as dependências e baixe o [VictSim3 do professor Tacla](https://github.com/tacla/VictSim3) em uma pasta ao lado deste projeto. A revisão abaixo é a que usei nos testes.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/tacla/VictSim3.git ../VictSim3
git -C ../VictSim3 checkout --detach 71f3142104755ab54b0f90b1f732f3f2c411efba
python sistema-final/main.py
```

O comando executa primeiro a configuração relaxada (4.000 unidades de tempo para cada explorador e 2.000 para cada socorrista) e depois a restrita (400 e 200). Os modelos já estão treinados. O programa usa os dados de `datasets/env/75x75_410v` e `datasets/vict/410v` do simulador e ajusta o espaço nas coordenadas da base em uma cópia temporária.

Para executar uma configuração por vez ou acompanhar a missão na janela do Pygame, use um dos comandos abaixo. No modo gráfico, aguarde o fim e pressione Enter no terminal. Se já tiver o simulador em outra pasta, acrescente `--sim /caminho/para/VictSim3`.

```bash
python sistema-final/main.py --config relaxada
python sistema-final/main.py --config restrita --janela
```

Cada execução atualiza a pasta correspondente em `resultados/sistema-final/`.

- `passos.csv` registra a posição, o ciclo, o tempo consumido e a ação de cada agente. A ação `kit` confirma o atendimento.
- `metricas.csv` resume os resultados por agente. A matriz em `triagem.csv` compara as classes reais e previstas, sem exportar os sinais vitais individuais.
- `agente_i/rota.txt` contém a sequência planejada. Cada `cluster_j.txt` preserva a ordem das visitas daquele agrupamento, inclusive as que ficaram pendentes por falta de tempo.

Execute as células do notebook 05 em ordem para atualizar as tabelas e os mapas. Para rodar as duas simulações a partir do próprio notebook, mantenha o VictSim3 no caminho padrão e defina `REEXECUTAR = True` na primeira célula de código.
