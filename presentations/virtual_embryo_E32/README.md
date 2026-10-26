# Virtual Embryo — apresentação E32

15 slides convencionais, widescreen 16:9, em português brasileiro. E32 é o método principal: small, PCA32/K32, beta 0,20; configuração final efetivamente salva, e não inferida de defaults.

## Entrega e uso

- `apresentacao.html`: versão editável e autossuficiente, com SVGs incorporados; funciona offline. Abra no navegador.
- `apresentacao.pdf`: 15 páginas de 960 × 540 pontos, uma por slide.
- `roteiro.md`: explicações e pendências, separadas por slide; duração sugerida 15–20 minutos.
- `data/`: CSVs de métricas, heatmaps, zeros, grade, históricos e configuração efetiva.
- `fontes.json`: caminhos, origem das afirmações e hashes das fontes consultadas.
- `preview/`: capturas de todos os slides, incluindo modo de impressão.
- `validation.json`: navegação, limites do layout e verificação estrutural do PDF.

Navegação: setas, espaço e PageUp/PageDown. Home/End: primeiro/último slide. F: tela cheia. P: imprimir/exportar. O botão PDF/imprimir usa o formato de página definido no HTML; ative gráficos de fundo, desative cabeçalhos/rodapés do navegador e mantenha escala 100%. O PDF entregue já foi exportado com essas propriedades.

Edite texto, CSS e SVG diretamente no HTML. Para reconstruir figuras e conteúdo a partir dos resultados existentes, edite `build.py`. Os CSVs podem ser abertos em planilhas. A exportação automatizada usa `render.mjs`; o caminho do Playwright e do Chromium é específico deste ambiente e pode ser ajustado em outra máquina.

## Comandos executados

```bash
uv run --no-sync python presentations/virtual_embryo_E32/build.py
LD_LIBRARY_PATH=/tmp/ve-explainer-tools/libs/root/usr/lib/x86_64-linux-gnu node presentations/virtual_embryo_E32/render.mjs
```

Também foram usados Python/Pillow para contact sheets e biblioteca padrão para verificar `/Type /Page`, `/MediaBox`, hashes e o ZIP. A inspeção visual revisou os 15 slides, as três folhas de contato de impressão e os gráficos ampliados. Foram corrigidos os slides 6, 8, 9, 12 e 13 por excesso de altura; ampliadas fontes dos gráficos; aplicado arredondamento decimal consistente. Não foram executados treino, encoder.fit, scorer, inferência nova, downloads de dados ou modificações em `.h5ad`.

## Resultados e critérios

- 15/15 slides renderizados e inspecionados; nenhum conteúdo sinalizado além do rodapé após os ajustes.
- Navegação por teclado verificada; PDF com 15 páginas 16:9, sem controles de navegação.
- Contagens locais recalculadas em 512 × 32.285 entradas: referência E8.5 87,678089%; alvo E9.5 87,829221%; E29 small com resíduo 59,805698%; E32 small beta 0,10 e 0,20 73,323053%.
- E32 local small beta 0,20: DE 0,4355, direção 0,4450, MMD 0,01858 e variograma 0,000967. Controle E29 da mesma execução e baseline group_delta aparecem separadamente.
- Total do site E32 informado: 50,55, apresentado como 50,6; baseline copy-last informado 50,0. Não equivale à escala das métricas locais.
- Critérios da apresentação atendidos: editável + PDF, notas, dados, fontes, widescreen, português, E32 principal, zero treino.

## Limitações e próximo passo

Sete pontos E34 têm resultado não disponível nesta árvore. Scores do site são informados pela documentação, sem exportação original; E31 não identifica variante. Porcentagens do decoder cru e referência selecionada são de auditoria V003 registrada, cujos artefatos não estão disponíveis nesta árvore; não foram regeneradas. A candidata E32 de 1.500 células foi autorizada fora do gate conjunto do trio, e a diferença de contagem limita comparações com candidatas de 2.500. E9.5 reservado é avaliação da transição conhecida, não validação temporal de E10.5. Não há evidência de significância ou estabilidade do ganho total.

Próximo passo recomendado: ensaiar com o roteiro e recuperar os sete artefatos E34 antes de preencher a grade. O marco científico M5/M7 foi preservado.
