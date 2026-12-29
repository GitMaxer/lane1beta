"""Experimental native-CA3 recurrence policies; observed physical writer states only."""
from dataclasses import dataclass
import math
import torch

ARMS=('stock','bipolar_rms','bipolar','bipolar_no_seq','deflate','source_hebb','source_cov','source_proj','source_proj_seq','all_proj')
def bipolar(x):
    return torch.where(x>=x.mean(dim=-1,keepdim=True),torch.ones_like(x),-torch.ones_like(x))
def rms(x):
    return x.square().mean(dim=-1,keepdim=True).sqrt()
def noisy(x,amount,seed):
    if amount==0:return x
    g=torch.Generator(device=x.device).manual_seed(seed)
    n=torch.randn(x.shape,generator=g,device=x.device,dtype=x.dtype)
    n=n-(n*x).sum(dim=-1,keepdim=True)/x.square().sum(dim=-1,keepdim=True).clamp_min(1e-8)*x
    return (x+float(amount)*rms(x)*n/rms(n).clamp_min(1e-8)).clamp_min(0)
def nodiag(w):
    w=w.clone();w.fill_diagonal_(0);return w
def project(x,ridge=.10):
    # Ridge projection using observed rows only: X^T(XX^T+λI)^-1X.
    # SVD handles rank deficiency and duplicate rows without inventing owners.
    _,s,v=torch.linalg.svd(x,full_matrices=False)
    lam=ridge*x.shape[-1]
    return nodiag((v.T*(s.square()/(s.square()+lam)))@v)
@dataclass
class Bank:
    w:torch.Tensor
    seq:torch.Tensor
    assoc:torch.Tensor
    matrices:dict
    mean:torch.Tensor
    anchors:torch.Tensor
    labels:list

def build(w,seq,assoc,source_rows,all_rows,labels):
    source=bipolar(source_rows.flatten(1));all_=bipolar(all_rows.flatten(1))
    mean=source.mean(0)
    z=source-mean
    eig,u=torch.linalg.eigh(w)
    common=eig[-1]*torch.outer(u[:,-1],u[:,-1])
    matrices={'deflate':nodiag(w-common),'source_hebb':nodiag(source.T@source/source.shape[-1]),
              'source_cov':nodiag(z.T@z/z.shape[-1]),
              'source_proj':project(source),'all_proj':project(all_)}
    return Bank(w.clone(),seq.clone(),assoc.clone(),matrices,mean,source,list(labels))

def retrieve(bank,x,steps,arm,cue_gain=.1,trace=False):
    if arm not in ARMS:raise ValueError('arm')
    if not torch.isfinite(x).all() or x.shape[-1]!=bank.w.shape[-1]:raise ValueError('cue')
    if arm=='stock':
        state=x.clone();drive=x
    elif arm=='bipolar_rms':
        drive=bipolar(x)*rms(x);state=drive.clone()
    else:
        drive=bipolar(x);state=drive.clone()
    w=bank.matrices.get(arm,bank.matrices['source_proj'] if arm=='source_proj_seq' else bank.w)
    seqgain=.35 if arm in ('stock','bipolar_rms','bipolar','deflate','source_proj_seq') else 0.
    # For projector and source-cov variants this is a separate source lane;
    # association matrix is not rewritten, but held constant. In the actual
    # tested native state assoc is zero, verified by the probe.
    assoc=drive@bank.assoc.T
    states=[]
    for _ in range(steps):
        if arm=='source_cov':
            rec=(state-bank.mean)@w.T
            bias=torch.atanh(.5*bank.mean.clamp(-.999,.999))
        else:
            rec=state@w.T;bias=0.
        seq=state@bank.seq.T
        f=2.*rec+seqgain*seq+2.*assoc+cue_gain*drive+bias
        state=torch.tanh(f)
        if trace:states.append(state.detach().clone())
    rr=float(rms(rec));sr=abs(seqgain)*float(rms(seq));ar=float(rms(assoc));cr=abs(cue_gain)*float(rms(drive))
    total=rr+sr+ar+cr
    metrics=dict(recurrent_drive_rms=round(rr,6),assoc_drive_rms=round(ar,6),sequence_drive_rms=round(sr,6),cue_bias_rms=round(cr,6),attractor_share=round(rr/total,4) if total else 0.,n_steps=steps)
    return (state>0).float(),metrics,states

def score(x,anchors,owner):
    b=bipolar(x.flatten().unsqueeze(0)) if x.min()<0 or x.max()>1 else torch.where(x.flatten()>0,torch.ones_like(x.flatten()),-torch.ones_like(x.flatten())).unsqueeze(0)
    # Caller passes bipolar writer/reference patterns or binary completed code.
    sim=((b*anchors).mean(-1)+1.)*.5
    best=float(sim.max()); winners=(sim==sim.max()).nonzero().flatten().tolist()
    ordered=sim.sort(descending=True).values
    result=dict(best=best,winners=winners,top_margin=float(ordered[0]-ordered[1]) if len(ordered)>1 else 1.)
    if owner is not None:
        target=float(sim[owner]);other=sim.clone();other[owner]=-1
        result.update(target=target,margin=target-float(other.max()),unique=winners==[owner])
    return result

def pre_score(x,anchors,owner):
    return score(bipolar(x),anchors,owner)

def stats(bank,source_rows,all_rows):
    w=bank.w;eig,u=torch.linalg.eigh(w);tr=torch.linalg.svdvals(w)
    source=bipolar(source_rows.flatten(1));all_=bipolar(all_rows.flatten(1))
    def info(rows):
        occ=(rows>0).float().mean(0)
        return dict(n=len(rows),unique=len(torch.unique(rows,dim=0)),active_mean=float((rows>0).float().mean()),mean_vector_rms=float(rms(rows.mean(0))),fixed_units=int(((occ==0)|(occ==1)).sum()),rank=int(torch.linalg.matrix_rank(rows)),occupancy=occ.tolist())
    return dict(native_top_eigen=float(eig[-1]),native_bottom_eigen=float(eig[0]),native_top_five=eig[-5:].tolist(),
                spectral_energy_fraction=float(eig[-1].square()/eig.square().sum().clamp_min(1e-8)),
                common_alignment=float(torch.abs(u[:,-1]@torch.nn.functional.normalize(all_.mean(0),dim=0))),
                sequence_norm=float(bank.seq.norm()),association_norm=float(bank.assoc.norm()),source=info(source),all=info(all_),
                matrix_norms={k:dict(fro=float(v.norm()),top=float(torch.linalg.eigvalsh(v)[-1])) for k,v in bank.matrices.items()})
