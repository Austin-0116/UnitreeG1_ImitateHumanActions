set -eu
d=demo_data/quality_checks/g1_batch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
run_one(){
    seq=$1
    echo "$(date) $seq start"
    python -u "$d/solve.py" "$seq" > "$d/$seq/solve.log" 2>&1 && echo "$(date) $seq done" || echo "$seq failed"
}
export d
export -f run_one
xargs -P 5 -n 1 bash -c 'run_one "$1"' _ < "$d/list"
