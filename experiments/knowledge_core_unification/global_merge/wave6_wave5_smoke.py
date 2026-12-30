"""Run unchanged Wave5 suite registry with the new Orange dependencies explicit."""
import wave5_smoke as base
base.suites[:]=[(n,p,(*extra,base.B/'blue_hmce_identity',base.B/'blue_hmce_engineering',base.B/'blue_phase_credit') if n=='orange-hdc' else extra,pattern) for n,p,extra,pattern in base.suites]
if __name__=='__main__':base.main()
