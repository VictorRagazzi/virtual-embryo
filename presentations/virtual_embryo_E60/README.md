# Virtual Embryo — apresentação E60

14 slides, 16:9, pt-BR. Continuação da apresentação `virtual_embryo_E32`: mesmo padrão visual, com paleta pedida pelo responsável (só verde e vermelho; azul apenas para células) e rodapé sem fontes (fontes ficam em `fontes.json` e no roteiro) (o CSS base e a navegação são copiados do HTML do E32 pelo `build.py`). Cobre apenas: como o Nyström + PCA é aplicado e por quê, o que se perde sem os marcos (só PCA: E061/E062, −4 a −6 pontos no LB), testes de arquitetura (E052/E058, só LB), γ global (E040/E059) e a falha do score local em escolher γ (E054/E046), e γ por grupo (E055, E057 + E060).

## Arquivos

- `apresentacao.html`: autossuficiente, offline; setas/espaço navegam, P imprime, F tela cheia.
- `apresentacao.pdf`: 14 páginas 16:9.
- `roteiro.md`: notas do apresentador por slide (explicação detalhada do PCA no slide 3–5).
- `data/leaderboard.csv`: totais e componentes de LB usados; `data/perfil_gama.csv`: γ por grupo do passo 2 (aplicar direto, reconstruído como c / r do perfil invertido, c ajustado à faixa registrada 0,66–2,03) e do passo 4 (invertido, média 2).
- `fontes.json`: hashes SHA-256 das fontes lidas.
- `preview/`: capturas de todos os slides (tela e impressão); `validation.json`: navegação e limites do layout.

## Reconstrução

```bash
uv run --no-sync python presentations/virtual_embryo_E60/build.py
PLAYWRIGHT_MODULE=<node_modules>/playwright/index.mjs PLAYWRIGHT_BROWSERS_PATH=<browsers> \
  LD_LIBRARY_PATH=<libs com libnss3/libnspr4/libasound> node presentations/virtual_embryo_E60/render.mjs
```

Os números de LB vêm de `docs/EXPERIMENTS.md` (anotados por `src/scripts/submit_queue.py`) e estão escritos no `build.py`; o perfil γ do E060 é lido de `outputs/population_transformer/E060/group_gamma_lb2.json`. Não foram executados treino, scorer, inferência nem leitura de `.h5ad`.

## Limitações

- Desenhos do Nyström, dos ícones e das setas de γ são esquemáticos (valores didáticos).
- Os perfis por grupo de E054/E055/E057 não estão mais em `outputs/`; o E057 aparece via perfil do E060 (mesmo r_k × 2) e o E055 só pela regra e o resultado registrados.
- Escolhas de γ foram feitas no LB (risco de sobreajuste ao LB); o perfil E057 é post hoc e o E060 foi confirmado em um único checkpoint.
