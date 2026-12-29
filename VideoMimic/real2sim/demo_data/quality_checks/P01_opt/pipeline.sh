set -eu
q=demo_data/quality_checks
p=$q/P01_megasam
d=$q/P01_opt
exec 9>"$d/lock"
flock -n 9 || exit 1
bash "$p/full.sh" > "$p/complete.log" 2>&1
bash "$d/full.sh" > "$d/full.log" 2>&1
OMP_NUM_THREADS=2 python "$d/eval.py" "$d/full"
