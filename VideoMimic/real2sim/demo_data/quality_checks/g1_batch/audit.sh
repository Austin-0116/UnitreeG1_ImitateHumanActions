set -eu
export OPENBLAS_NUM_THREADS=1
d=demo_data/quality_checks/g1_batch
xargs -P 4 -n1 python "$d/audit.py" < "$d/list"
