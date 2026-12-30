# Y198 summary-only certificate, bounded scratch
Portable CPUScoreLease currently computes full per-rival output bound only
to discard it after extracting scalar certificate metrics. Keep the
existing public full-bound diagnostic unchanged. Test a summary-only path
which reuses the individual bound buffer after preserving original
individual slack; optimizes memory but retains bitwise scalar values and
exact fallback/winner decisions, same full FP32 scoring. Prechosen actual
Y161 codecs and two independently qualified Y143 actual cohorts, all72
recorded read/score and certificate parity; adversarial ties/nonfinite/
refinement-limit boundaries. Measure isolated certificate time and peak
scratch, not whole native performance. Only integrate if parity exact and
measurable scratch improvement. No hook/default/main/shared.
