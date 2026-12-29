set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
~/miniconda3/envs/vm1recon/bin/python -u demo_data/quality_checks/P01_megasam/cache_run.py --video-dir demo_data/input_images/P01_xiadun/cam01 --out-dir demo_data/input_megasam --start-frame 0 --end-frame 329 --stride 1 --buffer 352 --gsam2 --localhub
