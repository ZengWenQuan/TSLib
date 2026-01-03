#!/bin/bash

PARALLEL_JOBS=${1:-4}

echo "=== MSTFN_LGD_VarHead Complete Hyperparameter Search ==="

bash scripts/MSTFN_LGD_VarHead/long_term_forecast/ETTh1_hypersearch.sh $PARALLEL_JOBS
bash scripts/MSTFN_LGD_VarHead/long_term_forecast/ETTh1_hypersearch_192.sh $PARALLEL_JOBS
bash scripts/MSTFN_LGD_VarHead/long_term_forecast/ETTh1_hypersearch_336.sh $PARALLEL_JOBS
bash scripts/MSTFN_LGD_VarHead/long_term_forecast/ETTh1_hypersearch_720.sh $PARALLEL_JOBS

echo "=== All Completed: 144 experiments ==="
