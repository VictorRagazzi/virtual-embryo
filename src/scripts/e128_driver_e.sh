#!/bin/bash
# Driver E128 fase e (basis real + tau + delta por grupo, warm start da fase d). Espera o driver d terminar.
cd /home/torugo/projetos/virtual-embryo
L=outputs/population_transformer/E128/logs
R=outputs/population_transformer/E128
while [ ! -e $L/driver_d_done ]; do sleep 60; done
run() { # tag alvos warm
  uv run --no-sync python -m src.scripts.run_e128_real_fit --alvos "$2" --budget 1200 --seed 0 --sigma0 0.2 --basis real --tau \
    --group-delta 5 --warm "$R/$3" --tag "$1" > $L/real_fit_$1.log 2>&1
}
lote() { for spec in "$@"; do IFS=: read -r t a w <<< "$spec"; run "$t" "$a" "$w" & sleep 45; done; wait; }
lote e_all:E080,E110,E094,daniel,bahia:real_fit_d_all e_loo_E080:E110,E094,daniel,bahia:real_fit_d_loo_E080 e_loo_E110:E080,E094,daniel,bahia:real_fit_d_loo_E110
lote e_loo_E094:E080,E110,daniel,bahia:real_fit_d_loo_E094 e_loo_daniel:E080,E110,E094,bahia:real_fit_d_loo_daniel e_loo_bahia:E080,E110,E094,daniel:real_fit_d_all
echo done > $L/driver_e_done
