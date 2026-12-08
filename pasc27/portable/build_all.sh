#!/bin/bash
# Builds every input of the runs from nothing: hidden grid, synthetic dataset, base graph, EQ graphs. CPU only.
# usage: source env.sh; ./build_all.sh [group sizes, default "16 32 64 128 256 512"; with PASC27_SMOKE=1: "4"]
# Benchmark: about 50 GB of host memory, 35 GB of disk for the dataset and 4 GB per graph; about 15 minutes for the
# dataset and the base graph, then under a minute per EQ graph. Reduced configuration (PASC27_SMOKE=1): about a minute
# and 1 GB of disk. Steps whose output exists are skipped.
set -euo pipefail
: "${PASC27_WORK:?source env.sh first}"
if [[ "${PASC27_SMOKE}" == 1 ]]; then default_sizes="4"; default_ndates=100; else default_sizes="16 32 64 128 256 512"; default_ndates=400; fi
sizes=${*:-${default_sizes}}
ndates=${PASC27_NDATES:-${default_ndates}}
name=${PASC27_NAME}
mkdir -p "${PASC27_BASE_GRAPHS}" "${PASC27_GRAPHS}" "${PASC27_OUT}"
cd "${PASC27_PORTABLE}"

[[ -f "${PASC27_BASE_GRAPHS}/grid-o${PASC27_HIDDEN_N}.npz" ]] \
    || python make_grid.py "${PASC27_HIDDEN_N}" "${PASC27_BASE_GRAPHS}/grid-o${PASC27_HIDDEN_N}.npz"
[[ -f "${PASC27_DATASET}/.zattrs" && -f "${PASC27_DATASET}/data/$((ndates - 1)).0.0.15" ]] \
    || python make_dataset.py "${PASC27_DATASET}" --n "${PASC27_DATA_N}" --ndates "${ndates}" --ndistinct 4 --link "${PASC27_LINK:-hard}"
[[ -f "${PASC27_BASE_GRAPHS}/${name}.pt" ]] || python build_graph.py graph_k17.yaml "${PASC27_BASE_GRAPHS}/${name}.pt"

cd "${PASC27_KIT}/graphs"
for g in ${sizes}; do
    [[ -f "${PASC27_GRAPHS}/${name}_eq${g}.data_perm.npy" ]] \
        || python build_eq_graph.py "${PASC27_BASE_GRAPHS}/${name}.pt" "${PASC27_GRAPHS}/${name}_eq${g}.pt" "${g}"
done
# largest processor halo and number of peers of both partitions (input of the step-time model), for every group
# size whose EQ graph exists, not only those of this call
all_sizes=$(for f in "${PASC27_GRAPHS}/${name}"_eq*.data_perm.npy; do b=${f##*_eq}; echo "${b%%.*}"; done | sort -n | tr '\n' ' ')
# shellcheck disable=SC2086
python halo_static.py "${PASC27_BASE_GRAPHS}/${name}.pt" "${PASC27_GRAPHS}/${name}_eq{P}.pt" "${PASC27_OUT}/${name}_halo_static.json" ${all_sizes}
echo "inputs ready under $(dirname "${PASC27_OUT}")"
