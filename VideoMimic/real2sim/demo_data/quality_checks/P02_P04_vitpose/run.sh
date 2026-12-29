set -eu
v=demo_data/quality_checks/P02_P04_vitpose
exec 9>"$v/lock"
flock -n 9 || exit 1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for src in demo_data/input_images/P0{2,3,4}_*; do
 name=$(basename "$src")
 out=demo_data/input_2d_poses/$name/cam01
 if test -e "$out"; then continue; fi
 echo "$name start"
 flock -s "$v/gpu" python -u stage0_preprocessing/vitpose_2d_poses.py --video-dir "$src/cam01" --bbox-dir "demo_data/input_masks/$name/cam01/json_data" --output-dir "$out" --vis > "$v/$name.log" 2>&1 || { echo "$name failed"; break; }
 echo "$name done"
done
