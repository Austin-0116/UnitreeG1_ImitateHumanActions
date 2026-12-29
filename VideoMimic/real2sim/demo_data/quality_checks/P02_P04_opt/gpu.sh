set -eu
d=demo_data/quality_checks/P02_P04_opt
p=demo_data/quality_checks/P01_megasam
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
exec 9>"$d/lock"
flock -n 9 || exit 1
py=~/miniconda3/envs/vm1recon/bin/python
for action in xiadun handsup hello kiss tabu zhuanti; do
 for person in P02 P03 P04; do
  name=${person}_$action
  folder=$d/$name
  mkdir -p "$folder"
  test ! -f "$folder/verified" || continue
  test ! -f "$folder/ready" || continue
  while [ "$(find "$d" -name ready | wc -l)" -ge 2 ] || [ "$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" -lt 16 ]; do sleep 30; done
  src=demo_data/input_images/$name/cam01
  n=$(find -L "$src" -name '*.jpg' | wc -l)
  stride=$(((n+159)/160))
  export CACHE_FILE="$folder/cache.npz"
  for stage in depth refine; do
   test ! -e "$folder/$stage.ok" || continue
   echo "$(date) $name $stage $n $stride"
   "$py" -u "$p/long_$stage.py" --video-dir "$src" --out-dir "$folder" --start-frame 0 --end-frame "$n" --stride "$stride" --buffer 192 --gsam2 --localhub > "$folder/$stage.log" 2>&1
   touch "$folder/$stage.ok"
  done
  echo "$(date) $name dense"
  "$py" -u "$d/dense.py" "$name" > "$folder/dense.log" 2>&1
  touch "$folder/ready"
 done
done
