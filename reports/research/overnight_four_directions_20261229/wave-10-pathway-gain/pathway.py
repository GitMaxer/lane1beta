"""Research-only CA3 pathway weighting; reproduces native recurrence at gain 1."""
import math,torch
from ziwago.memory.hippocampus import _finite_sleep_scalar
def gain(ach,slope):
 a=float(ach);s=float(slope)
 if not math.isfinite(a) or not 0<=a<=2 or not math.isfinite(s) or s<0 or s>2:raise ValueError('invalid chemical gain')
 return max(.25,min(1.75,1.-s*(min(1.,a)-.5)))
def retrieve(h,cue,cue_gain=.1,*,slope=0.,fixed_dwell=False,return_trace=False):
 h._check_native_vector(cue,h.cfg.n_ca3,h.w_ca3,'CA3 retrieval cue')
 cue_gain=_finite_sleep_scalar(cue_gain,'CA3 cue gain')
 a=cue.clone();ach=float(getattr(h,'_ach',1.));ado=float(getattr(h,'adenosine',0.))
 theta_rec=.5*(1.-h.theta_osc());g=gain(ach,slope)
 dwell_ach=.5 if fixed_dwell else ach
 n_steps=max(2,int(h.cfg.ca3_steps*(1.5-.5*dwell_ach+.5*theta_rec)*(1.+.5*ado)))
 assoc=cue@h.w_ca3_assoc.t();history=[]
 for _ in range(n_steps):
  rec=a@h.w_ca3.t();seq=a@h.w_ca3_seq.t()
  a=torch.tanh(2.*g*rec+.35*g*seq+2.*assoc+cue_gain*cue)
  if return_trace:history.append(a.detach().clone())
 rr=float(rec.pow(2).mean().sqrt());sr=float(seq.pow(2).mean().sqrt());ar=float(assoc.pow(2).mean().sqrt());cr=float(cue.pow(2).mean().sqrt())
 cb=abs(cue_gain)*cr
 if not all(math.isfinite(v) for v in (rr,sr,ar,cb)):raise ValueError('Nonfinite CA3 retrieval drive')
 total=g*rr+cb+ar+.35*g*sr
 h.last_ca3_metrics=dict(recurrent_drive_rms=round(g*rr,6),assoc_drive_rms=round(ar,6),sequence_drive_rms=round(.35*g*sr,6),cue_bias_rms=round(cb,6),attractor_share=round(g*rr/total,4) if total>0 else 0.,n_steps=n_steps)
 return (a>0).float(),dict(gain=g,ach=ach,ado=ado,steps=n_steps,raw_auto_rms=rr,raw_seq_rms=sr,assoc_rms=ar,cue_rms=cr,trace=history)
