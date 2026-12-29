set -eu
d=demo_data/quality_checks/P02_P04_3d
until test -s "$d/P02_handsup/stats.json"; do sleep 3; done
if grep -q 'P02_P04_3d/run_vimo.py' /proc/217710/cmdline; then kill -TERM 217710; fi
exec 9>"$d/lock"
flock 9
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -u "$d/fast.py" > "$d/fast.log" 2>&1
export PYTHONPATH="$PWD/demo_data/quality_checks/P01_bstro:$PWD/third_party/bstro:$PWD:${PYTHONPATH:-}"
python -u "$d/bstro.py" > "$d/bstro.log" 2>&1
echo finished
