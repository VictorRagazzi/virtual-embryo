#!/bin/bash
# Driver E128 real_fit (basis real + tau): lotes de processos; proximo lote so quando o anterior termina.
cd /home/torugo/projetos/virtual-embryo
L=outputs/population_transformer/E128/logs
run() { # tag alvos
  uv run --no-sync python -m src.scripts.run_e128_real_fit --alvos "$2" --budget 800 --seed 0 --basis real --tau --tag "$1" > $L/real_fit_$1.log 2>&1
}
lote() { for spec in "$@"; do run "${spec%%:*}" "${spec#*:}" & sleep 45; done; wait; }
lote d_all:E080,E110,E094,daniel d_loo_E080:E110,E094,daniel d_loo_E110:E080,E094,daniel
lote d_loo_E094:E080,E110,daniel d_loo_daniel:E080,E110,E094
echo done > $L/driver_d_done
