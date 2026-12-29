set -eu
d=demo_data/quality_checks/P01_long
p=demo_data/quality_checks/P01_megasam
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
exec 9>"$d/lock"
flock -n 9 || exit 1
for name in hello zhuanti; do
  if test "$name" = hello; then n=1906; stride=12; else n=1310; stride=8; fi
  export CACHE_FILE="$d/$name.npz"
  for stage in depth refine; do
    if test "$stage" = depth && test -s "$CACHE_FILE"; then continue; fi
    if test -s "$d/$name.done"; then continue; fi
    echo "$name $stage"
    ~/miniconda3/envs/vm1recon/bin/python -u "$p/long_$stage.py" --video-dir "demo_data/input_images/P01_$name/cam01" --out-dir "$d" --start-frame 0 --end-frame "$n" --stride "$stride" --buffer 192 --gsam2 --localhub > "$d/$name-$stage.log" 2>&1
  done
  touch "$d/$name.done"
done
