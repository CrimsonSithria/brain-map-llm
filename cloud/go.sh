. cloud/run.sh
export MPLCONFIGDIR=/tmp/mpl
step() { n=$1; shift; [ -e done/$n ] && return 0; exec 9>/tmp/gate; flock 9
 while [ $(free -g|awk '/Mem/{print $4}') -lt 19 ]; do sleep 5; done
 echo "START $n $(date +%H:%M)"; "$@" > logs/$n.log 2>&1 9>&- & p=$!; i=0
 while kill -0 $p 2>/dev/null && [ $i -lt 24 ]; do sleep 5; i=$((i+1)); done; flock -u 9
 wait $p && touch done/$n && echo "OK $n $(date +%H:%M)" || { echo "FAILED $n"; return 1; }; }
good() { python - $1 <<'P'
import csv,glob,sys
r=[float(x["valid_mass"]) for f in glob.glob(f"runs/logprob/{sys.argv[1]}_seed1/conditions/adapter*.csv") for x in csv.DictReader(open(f)) if x["readout"]=="first_token"]
print("valid mass",sys.argv[1],[round(v,2) for v in r]); sys.exit(not(r and min(r)>=.9))
P
}
(while [ ! -e done/phq_adhd1 ] && pgrep -f adhd_seed1 >/dev/null; do sleep 5; done
for s in 1 2 3 4 5; do tr_ adhd $s && lp adhd $s && t adhd $s 50 && ev adhd $s; done; echo ADHD_DONE) &
(C=; for m in memory reward manipulation; do tr_ $m 1 && lp $m 1 && good $m && C=$m && break; done; echo "PICKED $C"
[ -n "$C" ] && for s in 1 2 3 4 5; do tr_ $C $s && lp $C $s && t $C $s; done; echo CONTROL_DONE) &
(sleep 60; for s in 1 2 3 4 5; do tr_ depression $s && lp depression $s && t depression $s 50; done; echo DEP_DONE) &
wait; echo ALL_DONE $(date)
