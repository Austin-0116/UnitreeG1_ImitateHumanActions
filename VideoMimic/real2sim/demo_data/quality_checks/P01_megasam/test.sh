set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
python -u stage1_reconstruction/megasam_reconstruction.py \
    --video-dir demo_data/input_images/P01_xiadun/cam01 \
    --out-dir demo_data/quality_checks/P01_megasam \
    --start-frame 60 --end-frame 84 --stride 1 --buffer 64 --gsam2 --localhub
