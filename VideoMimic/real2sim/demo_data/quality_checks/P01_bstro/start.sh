set -eu
q=demo_data/quality_checks/P01_bstro
export OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/third_party/bstro:$PWD:${PYTHONPATH:-}"
python -u "$q/run.py" "$@"
