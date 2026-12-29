set -eu
d=demo_data/quality_checks/P02_P04_3d
exec 9>"$d/lock"
flock -n 9 || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u "$d/run_vimo.py" > "$d/vimo.log" 2>&1
export PYTHONPATH="$PWD/demo_data/quality_checks/P01_bstro:$PWD/third_party/bstro:$PWD:${PYTHONPATH:-}"
python -u "$d/bstro.py" > "$d/bstro.log" 2>&1
echo finished
