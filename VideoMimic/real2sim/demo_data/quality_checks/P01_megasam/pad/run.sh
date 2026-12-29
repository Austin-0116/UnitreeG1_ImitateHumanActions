set -eu
p=demo_data/quality_checks/P01_megasam/pad
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
python "$p/prepare.py"
echo ready
flock demo_data/quality_checks/P02_P04_sam/gpu ~/miniconda3/envs/vm1recon/bin/python -u stage1_reconstruction/megasam_reconstruction.py --video-dir "$p/input_images/P01_xiadun/cam01" --out-dir "$p" --start-frame 0 --end-frame 24 --stride 1 --buffer 64 --gsam2 --localhub
