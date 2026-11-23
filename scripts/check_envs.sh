#!/bin/bash
for env in bdb casmi flwr gemma-agent; do
    echo "=== Checking env: $env ==="
    /home/syed/miniconda3/envs/$env/bin/python /home/syed/PhD/Zindi_Underwater/scripts/check_env.py
done
