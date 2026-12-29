set -eu
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu
d=demo_data/quality_checks/P01_opt
python -u "$d/scaled.py" demo_data/input_megasam/*P01_xiadun*0_329_subsample_1.h5 "$d/full"
