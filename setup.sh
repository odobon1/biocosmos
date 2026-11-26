#!/bin/bash
set -e

echo "============================= CUB data setup =============================="
./data_setup/cub/dataset.sh
python -m data_setup.cub.split_info

echo "========================= CUB metadata generation ========================="
python -m preprocessing.cub.class_data
python -m preprocessing.cub.phylo
python -m preprocessing.cub.rank_encs
python -m preprocessing.cub.split_gen

echo "===================== Lepidoptera metadata generation ====================="
python -m preprocessing.leps.synonyms
python -m preprocessing.leps.cids2commons
python -m preprocessing.leps.class_data
python -m preprocessing.leps.phylo
python -m preprocessing.leps.rank_encs
python -m preprocessing.leps.split_gen

echo "============================ Plot Phylogenies ============================="
python -m preprocessing.common.plot_phylo_trees

echo "========================== Building image cache ==========================="
python -m tools.build_img_cache
