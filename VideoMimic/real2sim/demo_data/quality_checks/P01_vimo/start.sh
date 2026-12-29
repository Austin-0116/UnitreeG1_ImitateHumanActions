set -eu
cache=$HOME/.cache/vm_stage0/vimo
until grep -q '^PASS' "$cache/log" && grep -q 'SMPL_NEUTRAL.pkl ' "$cache/body.log"; do
    sleep 5
done
export OMP_NUM_THREADS=4
python -u demo_data/quality_checks/P01_vimo/run.py
