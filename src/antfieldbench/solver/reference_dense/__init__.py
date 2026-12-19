"""Strategy A — dense CPU FP64 reference oracle (M1, PLAN.md §4).

Not implemented at M0. Value: transparency and correctness on small/medium
problems — strict preflight memory estimates, inspectable dense complex
assembly, SciPy/LAPACK direct solve. This is *not* called sparse MoM.
"""
