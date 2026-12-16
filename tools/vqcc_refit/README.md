# VQCC own micro-search (2026-12-17)
Layout expected (scratch): run/kickmix.so, v/dfthcsos/ (verifier package + FCIDUMP), best/c/dfthcsos/submission.npz,
code/ (these scripts, run from there). a0.kmx = angle_k_0.kmb exported with kickmix.

- errs.py / lp.py: exact phase error of the invsqrt circuit for all 3.13M x; LP over the 33 rotation angles.
  Result: current angles are LP-optimal; no rotation can be dropped; adding one gains <= 7% margin. CLOSED.
- chem.py: metrics + gradients of the chemistry factorisation (w, W), matches the verifier exactly.
- ob.py: coordinate descent on the one-body angle words -> error_1 0.0200 -> 0.0155 (official evaluate_words).
- opt.py: alternate w/W descent with word descent (lambda_eff falls while error_1 has slack).
- tr.py / tr2.py: GF(2) trace of a loader: which word changes are possible with no extra Toffoli.
  Result: 0-9 free dimensions on one-body rows per loader -> new words cannot be loaded by the public loaders.
  Unlock = a loader compiler that takes arbitrary one-body words at the same Toffoli count.
  (tr.py SEG/KMX come from env var KMX; scripts are exploratory.)
