set -eu
q=demo_data/quality_checks
p=$q/P01_megasam
d=$q/P01_opt
exec 9>"$d/lock"
flock -n 9 || exit 1
while test -e /proc/182753 && grep -q cache.sh /proc/182753/cmdline; do sleep 5; done
grep -q "Saved pre-CVD data" "$p/cache.log"
bash "$p/resume.sh" > "$p/resume.log" 2>&1
bash "$d/full.sh" > "$d/full.log" 2>&1
OMP_NUM_THREADS=2 python "$d/eval.py" "$d/full"
