"""Internal CA3 cue coordinate alignment to native centered storage contract."""
import torch,math
from pathway import gain
def aligned(cue,kind):
 if kind=='raw':return cue
 mean=cue.mean(dim=-1,keepdim=True);rms=cue.square().mean(dim=-1,keepdim=True).sqrt()
 if kind=='center':x=cue-mean
 elif kind=='bipolar':x=torch.where(cue>=mean,torch.ones_like(cue),-torch.ones_like(cue))
 else:raise ValueError('unknown coordinate mode')
 # Degenerate raw cue is uninformative; never manufacture a bipolar pattern.
 variation=(cue-mean).norm(dim=-1,keepdim=True)>1e-8
 scale=x.square().mean(dim=-1,keepdim=True).sqrt().clamp_min(1e-8)
 return torch.where(variation,x*rms/scale,cue)
def retrieve_aligned(h,cue,kind,*,init_only=False,slope=0.,cue_gain=.1):
 h._check_native_vector(cue,h.cfg.n_ca3,h.w_ca3,'CA3 retrieval cue')
 x=aligned(cue,kind);a=x.clone();drive=cue if init_only else x
 ach=float(h._ach);ado=float(h.adenosine);g=gain(ach,slope)
 n=max(2,int(h.cfg.ca3_steps*(1.5-.5*ach+.5*.5*(1.-h.theta_osc()))*(1+.5*ado)))
 assoc=drive@h.w_ca3_assoc.t()
 for _ in range(n):
  rec=a@h.w_ca3.t();seq=a@h.w_ca3_seq.t()
  a=torch.tanh(2.*g*rec+.35*g*seq+2.*assoc+cue_gain*drive)
 rr=float(rec.pow(2).mean().sqrt());sr=float(seq.pow(2).mean().sqrt());ar=float(assoc.pow(2).mean().sqrt());cr=abs(cue_gain)*float(drive.pow(2).mean().sqrt());total=g*rr+.35*g*sr+ar+cr
 h.last_ca3_metrics=dict(recurrent_drive_rms=round(g*rr,6),assoc_drive_rms=round(ar,6),sequence_drive_rms=round(.35*g*sr,6),cue_bias_rms=round(cr,6),attractor_share=round(g*rr/total,4) if total else 0.,n_steps=n)
 return (a>0).float(),dict(gain=g,ach=ach,aligned_sha=None,steps=n)
