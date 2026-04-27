#!/bin/bash

cd "$(dirname "$0")" || exit 1

for script in ETTh1.sh ETTh2.sh ETTm1.sh ETTm2.sh Weather.sh; do
    bash "$script" &
done

wait
