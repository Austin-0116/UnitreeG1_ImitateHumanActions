set -eu
v=demo_data/quality_checks/P02_P04_vitpose
export OPENBLAS_NUM_THREADS=1
for src in demo_data/input_images/P0{2,3,4}_*; do
 name=$(basename "$src")
 if test -s "$v/$name.json"; then continue; fi
 until grep -q "^$name done" "$v/run.log"; do
   if grep -q failed "$v/run.log"; then exit 1; fi
   sleep 15
 done
 python "$v/check.py" "$name"
done
echo complete
