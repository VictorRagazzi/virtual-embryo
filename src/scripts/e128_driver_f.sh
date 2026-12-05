#!/bin/bash
# Driver E128 fase f (cadeia substituto + completo). Espera o driver e terminar.
cd /home/torugo/projetos/virtual-embryo
L=outputs/population_transformer/E128/logs
R=outputs/population_transformer/E128
while [ ! -e $L/driver_e_done ]; do sleep 60; done
ALL=E080,E110,E094,daniel,bahia
run() { # tag alvos warm
  uv run --no-sync python -m src.scripts.run_e128f_chain --alvos "$2" --warm "$R/$3" --tag "$1" --rounds 2 \
    --budget-a 8000 --budget-b 400 --lam 0.05 --seed 0 --n-per-cluster 32 > $L/real_fit_$1.log 2>&1
}
lote() { for spec in "$@"; do IFS=: read -r t a w <<< "$spec"; run "$t" "$a" "$w" & sleep 45; done; wait; }
loo() { echo $ALL | tr ',' '\n' | grep -v "^$1$" | paste -sd,; }
lote f_all:$ALL:real_fit_e_all f_loo_E080:$(loo E080):real_fit_e_loo_E080 f_loo_E110:$(loo E110):real_fit_e_loo_E110
lote f_loo_E094:$(loo E094):real_fit_e_loo_E094 f_loo_daniel:$(loo daniel):real_fit_e_loo_daniel f_loo_bahia:$(loo bahia):real_fit_e_loo_bahia
echo done > $L/driver_f_done
