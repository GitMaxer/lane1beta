"""Prospective Y489 held-only owner capture: same exact Y483 native protocol,
no FIT/CAL recalibration. Six new seeds fixed before any observation.
"""
from experiments.knowledge_core_unification.yellow.y483 import capture as native
HELD=(27951,27953,27955,27957,27959,27961)
if __name__=='__main__':
 native.FIT=();native.CAL=();native.HELD=HELD;native.main()
