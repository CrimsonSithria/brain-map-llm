. cloud/run.sh
C=$1  # comparison map
( for s in 1 2 3 4 5; do tr_ adhd $s && lp adhd $s && t adhd $s 50 && ev adhd $s; done ) &
( for s in 1 2 3 4 5; do tr_ depression $s && lp depression $s && t depression $s 50; done ) &
( for s in 1 2 3 4 5; do tr_ $C $s && lp $C $s && t $C $s; done ) &
wait; echo ALL_DONE
