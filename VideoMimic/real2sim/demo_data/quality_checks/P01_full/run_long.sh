set -e
export PYTHONPATH="$HOME/.cache/vm_stage0/pydeps${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1

q=demo_data/quality_checks/P01_full
while test -e /proc/607627 && grep -q 'sam2_segmentation' /proc/607627/cmdline; do sleep 5; done
for name in hello zhuanti; do
  out=demo_data/input_masks/P01_$name/cam01
  test ! -e "$out"
  python "$q/stream_sam2.py" --video-dir "demo_data/input_images/P01_$name/cam01" --output-dir "$out" --offload-video-to-cpu > "$q/$name.log" 2>&1
  echo "$name complete"
done
