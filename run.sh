#!/bin/bash

echo "Starting experiments..."

python_envir="/home/dell/miniconda3/envs/grn/bin/python"

config_file="config/params.yml"

# Training script (relative to project root)
file_names=("train.py")

net_types=("STRING")
# "mDC" "hESC" "hHEP" "mESC" "mHSC-E" "mHSC-GM" "mHSC-L"
datasets=("mDC" "mHSC-E" "mHSC-GM" "hESC" "hHEP" "mESC" "mHSC-L")
gene_nums=(500)

cd "$(dirname "$0")"  # cd to project root

for ((i=1; i<=5; i++)); do
    for file_name in "${file_names[@]}"; do
        for net in "${net_types[@]}"; do
            for gene_num in "${gene_nums[@]}"; do
                for dataset in "${datasets[@]}"; do
                    echo "Running $file_name, dataset: $dataset, net: $net, genes: $gene_num, round: $i"
                    $python_envir $file_name --param_file $config_file --dataset $dataset --net_type $net --gene_num $gene_num --seed 42
                done
            done
        done
    done
done
