"""Wave5 named regression suites with explicit Wave7 Orange dependencies."""
import wave5_smoke as base
names=('blue_hmce_native','blue_hmce_identity','blue_hmce_engineering','blue_phase_credit','relation_panel','relation_native','relation_fact_proposal','native_pilot','pole_writer','pole_witness','orange_context_wave5','orange_context','vendored_frontier','core')
base.suites[:]=[(n,p,(*extra,*(base.B/z for z in names))if n=='orange-hdc'else extra,pattern)for n,p,extra,pattern in base.suites]
if __name__=='__main__':base.main()
