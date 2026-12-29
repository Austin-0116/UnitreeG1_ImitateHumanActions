set -eu
d=demo_data/quality_checks/P01_long
exec 9>"$d/qlock"
flock -n 9 || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -u "$d/optimize_sequences.py"
