set -eu
d=demo_data/quality_checks/g1_batch
export OPENBLAS_NUM_THREADS=1
for p in P02 P03 P04; do
  name=${p}_tabu
  (python "$d/step.py" "$name" && python "$d/audit.py" "$name") > "$d/$name/step.log" 2>&1 &
done
wait
