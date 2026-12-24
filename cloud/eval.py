"""Run the authors' run_eval.py unmodified, on Apple MPS."""
import sys, functools
sys.path.insert(0, "repo")
from psychllm_eval_v3 import patient, run_eval
run_eval.HFPatient = functools.partial(patient.HFPatient, device="cuda")
run_eval.main(sys.argv[1:])
