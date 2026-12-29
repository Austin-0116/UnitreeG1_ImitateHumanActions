set -eu
q=demo_data/quality_checks/P02_P04_sam
exec 9>"$q/lock"
flock -n 9 || exit 1
export PYTHONPATH="$HOME/.cache/vm_stage0/pydeps${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
for src in demo_data/input_images/P0{2,3,4}_*; do
  name=$(basename "$src")
  out=demo_data/input_masks/$name/cam01
  if test -s "$q/$name.json"; then continue; fi
  echo "$(date -Iseconds) $name start"
  if ! test -e "$out"; then
    flock "$q/gpu" python demo_data/quality_checks/P01_full/stream_sam2.py --video-dir "$src/cam01" --output-dir "$out" --offload-video-to-cpu > "$q/$name.log" 2>&1 || { echo "$name failed"; continue; }
  fi
  python "$q/check.py" "$name" || echo "$name check failed"
done
echo finished
