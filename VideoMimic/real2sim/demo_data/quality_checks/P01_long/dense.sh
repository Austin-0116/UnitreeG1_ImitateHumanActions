set -eu
d=demo_data/quality_checks/P01_long
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
while ! test -f "$d/zhuanti.done"; do sleep 10; done
~/miniconda3/envs/vm1recon/bin/python -u "$d/dense.py"
