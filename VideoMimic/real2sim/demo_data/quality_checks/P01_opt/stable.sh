set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu
d=demo_data/quality_checks/P01_opt
python -u "$d/stable.py" demo_data/quality_checks/P01_megasam/*.h5 "$d/stable"
