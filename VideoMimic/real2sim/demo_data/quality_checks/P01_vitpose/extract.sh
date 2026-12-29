set -e
q=demo_data/quality_checks/P01_vitpose
for name in "$@"; do
 out=demo_data/input_2d_poses/P01_$name/cam01
 test ! -e "$out"
 python -u stage0_preprocessing/vitpose_2d_poses.py --video-dir "demo_data/input_images/P01_$name/cam01" --bbox-dir "demo_data/input_masks/P01_$name/cam01/json_data" --output-dir "$out" --vis > "$q/$name.log" 2>&1
 echo "$name done"
done
