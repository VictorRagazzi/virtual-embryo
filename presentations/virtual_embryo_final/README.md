# Virtual Embryo — apresentação final (as três submissões E12.5)

10 slides, 16:9, pt-BR. Mesmo padrão visual de `virtual_embryo_E60` (CSS base e navegação copiados do E32 pelo `build.py`; verde/vermelho para bom/ruim e azul só para células). Cobre a 1ª submissão (E080, 68,93), a 2ª (E110 γ2, 65,09) e a extra pela conta do orientador (E094, 70,66): estratégia geral, filtros de cada uma (sem detalhes), composição nos 4 grupos (coração / sangue / ao redor / ambíguos), componentes da nota, falha do teste interno e a pista do E128.

## Arquivos

- `apresentacao.html`: autossuficiente e offline. Setas e espaço navegam, P imprime, F abre em tela cheia.
- `apresentacao.pdf`: 10 páginas 16:9.
- `roteiro.md`: notas do apresentador por slide.
- `compose.py`: calcula `data/composicao.csv`. Para E8.5/E9.5/E10.5 usa o rótulo oficial (`obs['celltype']`, todas as células); para os 3 arquivos E12.5 submetidos usa o kNN do E094. Só leitura. Os valores batem com o E121/E122.
- `data/leaderboard.csv`, `data/sangue.csv`, `data/ensaio_vs_lb.csv`: números usados nos gráficos (copiados de `docs/EXPERIMENTS.md`: E080, E086, E110–E112, E121, E122, E127, E128, E130).
- `fontes.json`: hashes SHA-256 das fontes. `preview/`: capturas. `validation.json`: navegação e limites do layout.

## Reconstrução

```bash
uv run --no-sync python presentations/virtual_embryo_final/compose.py   # ~1 min, lê .h5ad
uv run --no-sync python presentations/virtual_embryo_final/build.py
PLAYWRIGHT_MODULE=<node_modules>/playwright/index.mjs CHROME_PATH=~/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome \
  LD_LIBRARY_PATH=<libs com libnss3/libnspr4/libasound> node presentations/virtual_embryo_final/render.mjs
```

Não foram executados treino, scorer nem inferência do Transformer. A única computação nova é a classificação kNN dos 3 arquivos submetidos (`compose.py`).

## Limitações

- As classes previstas vêm de um classificador treinado em E8.5–E10.5 e aplicado a células previstas (mudança de distribuição).
- O teste interno da extra é a mesma receita sem a retirada de tecido: 1 passo 61,69 (E130, com corte 0,3) e 2 passos 58,48 (E085, sem corte). A dissecção não é medida pelo ensaio E10.5.
- O slide 9 vem do E128, que não passou no critério de deixar um arquivo de fora. É uma pista, não uma prova.
- As submissões mudam vários filtros ao mesmo tempo, então nenhum efeito isolado é identificável pelas notas.
