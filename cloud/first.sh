. cloud/run.sh
step base $PY cloud/adhd_tests.py --out runs/adhd --asrs-reps 50 &
tr_ adhd 1 && lp adhd 1 && t adhd 1 50; wait; echo FIRST_DONE
