"""Detached Y43-compatible full-vocabulary rehearsal forecast.

Every actual current ONSET source remains a probe. Only explicit prior source
candidates with actual ONSET+STOP history have a delta row. Missing STOP is
metadata, NEVER a zero/fabricated gradient or dropped vulnerable probe.
Reuses exact sealed v1 score arithmetic; does not alter it or native runtime.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,numpy as np
import full_utility as v1
PIN='9245eb40c396ff0b67f7a15afb7dc1ff36d87734dacce8422c560b92ba6b73c0'
require=v1.require

def _pin():require(hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest()==PIN,'exact qualified full-vocab v1 arithmetic')

def _sh(s):return type(s)is str and len(s)==64 and all(q in '0123456789abcdef'for q in s)

@dataclass(frozen=True)
class RectInput:
    probe_sources:tuple[str,...]
    candidate_sources:tuple[str,...]
    token_ids:tuple[int,...]
    y:np.ndarray             # [probe] actual scored ONSET target column
    baseline:np.ndarray      # [probe,V], explicit current full frozen projection
    coefficients:np.ndarray  # [candidate,2,probe], raw X_probe @ z_candidate
    gains:np.ndarray         # [candidate,2], exact historical gains
    errors:np.ndarray        # [candidate,2,V], original historical full CE bytes converted FP64
    phase_targets:np.ndarray # [candidate,2], actual ONSET/STOP target columns
    probe_contexts:tuple[int,...]
    known_cols:tuple[int,...] # actual probe target and historical phase target columns
    missing_STOP:tuple[str,...] # explicit missing actual STOP observations; noncandidate only
    probe_receipt_shas:tuple[str,...]
    candidate_receipt_shas:tuple[str,...]
    baseline_kind:str
    projector_sha:str


def eligible(x,byte_cap):
    _pin();require(type(x)is RectInput and type(byte_cap)is int and 1<=byte_cap<=536870912,'bounded detached rectangular input')
    n=len(x.probe_sources);m=len(x.candidate_sources)
    require(type(x.probe_sources)is tuple and type(x.candidate_sources)is tuple and 0<m<=n<=128 and len(set(x.probe_sources))==n and len(set(x.candidate_sources))==m and all(type(s)is str and 0<len(s)<=256 for s in x.probe_sources+x.candidate_sources),'bounded explicit probe/candidate identities')
    probe_index={s:i for i,s in enumerate(x.probe_sources)};require(set(x.candidate_sources)<=set(probe_index),'candidate must be a current probe source')
    require(type(x.missing_STOP)is tuple and len(x.missing_STOP)==len(set(x.missing_STOP)) and set(x.missing_STOP)<=set(probe_index) and set(x.missing_STOP).isdisjoint(x.candidate_sources),'missing actual STOP can never be a candidate')
    require(type(x.baseline)is np.ndarray and x.baseline.dtype==np.float64 and x.baseline.flags.c_contiguous and x.baseline.ndim==2 and x.baseline.shape[0]==n,'explicit current full matrix for every probe')
    _,v=x.baseline.shape;require(1<v<=65536 and type(x.token_ids)is tuple and len(x.token_ids)==v==len(set(x.token_ids))and all(type(t)is int and t>=0 for t in x.token_ids),'exact vocabulary inventory')
    require(type(x.y)is np.ndarray and x.y.dtype==np.int64 and x.y.flags.c_contiguous and x.y.shape==(n,) and np.all((0<=x.y)&(x.y<v)),'actual ONSET target columns for ALL probes')
    require(type(x.coefficients)is np.ndarray and x.coefficients.dtype==np.float64 and x.coefficients.flags.c_contiguous and x.coefficients.shape==(m,2,n),'actual projected update per eligible candidate, every probe')
    require(type(x.gains)is np.ndarray and x.gains.dtype==np.float64 and x.gains.flags.c_contiguous and x.gains.shape==(m,2) and np.all((0<=x.gains)&(x.gains<=1e6)),'actual candidate phase gains')
    require(type(x.errors)is np.ndarray and x.errors.dtype==np.float64 and x.errors.flags.c_contiguous and x.errors.shape==(m,2,v),'actual full CE per eligible candidate ONLY')
    require(type(x.phase_targets)is np.ndarray and x.phase_targets.dtype==np.int64 and x.phase_targets.flags.c_contiguous and x.phase_targets.shape==(m,2)and np.all((0<=x.phase_targets)&(x.phase_targets<v)),'actual candidate phase targets')
    require(np.array_equal(x.phase_targets[:,0],x.y[[probe_index[s]for s in x.candidate_sources]]),'same actual candidate ONSET as current source probe')
    require(type(x.probe_contexts)is tuple and len(x.probe_contexts)==n and all(type(c)is int for c in x.probe_contexts),'actual source context inventory')
    require(type(x.known_cols)is tuple and 2<=len(x.known_cols)<=128 and len(set(x.known_cols))==len(x.known_cols) and all(type(c)is int and 0<=c<v for c in x.known_cols) and set(map(int,x.y))|set(map(int,x.phase_targets.flat))<=set(x.known_cols),'actual known targets from ALL probes plus eligible phases')
    require(type(x.probe_receipt_shas)is tuple and len(x.probe_receipt_shas)==n and all(_sh(s)for s in x.probe_receipt_shas)and type(x.candidate_receipt_shas)is tuple and len(x.candidate_receipt_shas)==m and all(_sh(s)for s in x.candidate_receipt_shas)and _sh(x.projector_sha),'explicit separate caller provenance receipts')
    require(x.baseline_kind in ('current_full_training_claim','synthetic_completion','synthetic_oracle'),'declared baseline scope')
    estimate=x.errors.nbytes+x.coefficients.nbytes+x.gains.nbytes+x.y.nbytes+x.phase_targets.nbytes+6*x.baseline.nbytes
    require(estimate<=byte_cap,'bounded rectangular forecast allocation')
    require(all(np.isfinite(a).all()for a in (x.baseline,x.coefficients,x.gains,x.errors))and np.max(np.abs(x.errors))<=1.0000001 and np.max(np.abs(x.coefficients))<=1e6 and np.max(np.abs(x.baseline))<=1e12,'finite bounded forecast values')
    for j in range(m):
        for p in (0,1):
            e=x.errors[j,p];t=x.phase_targets[j,p];require(e[t]>=0 and not np.any(e[:t]>0)and not np.any(e[t+1:]>0)and abs(float(e.sum()))<1e-3,'exact full historical phase CE sign/support')
    return n,m,v,estimate,probe_index


def choose(x,*,prior,quota,dose=12,penalty=4.,top_k=32,method='bounded',byte_cap=268435456):
    n,m,v,estimate,pi=eligible(x,byte_cap)
    require(type(prior)is tuple and 0<len(prior)<=16 and len(set(prior))==len(prior)and all(type(c)is int and c in x.probe_contexts for c in prior)and type(quota)is int and 1<=quota<=32 and type(dose)is int and 1<=dose<=64 and quota*len(prior)==dose and type(top_k)is int and 1<=top_k<=256 and type(penalty)in (float,int)and np.isfinite(penalty)and penalty>=0 and method in ('bounded','dense','shortlist'),'explicit balanced prospective dose and method')
    contexts=tuple(x.probe_contexts[pi[s]]for s in x.candidate_sources)
    require(all(c in prior for c in contexts)and all(contexts.count(c)>=quota for c in prior),'prior-only eligible two-position inventory insufficient; refuse, no fake STOP')
    arrays=[('baseline',x.baseline),('coefficients',x.coefficients),('gains',x.gains),('errors',x.errors),('targets',x.y),('phase_targets',x.phase_targets)];pins={k:v1._shape_pin(a)for k,a in arrays}
    known=np.asarray(sorted(x.known_cols),dtype=np.int64);S=x.baseline.copy();y=x.y;top_k=min(v,top_k)
    def shortlist_margin(A):return v1._margin(A[:,known],np.searchsorted(known,y))
    start=shortlist_margin(S)if method=='shortlist'else(v1._margin(S,y)if method=='dense'else v1._fast_margin(S,y));current=start.copy();ext=v1._known_extrema(x.errors,known)if method=='bounded'else None
    chosen=[];recs=[];cert=fall=work=total=0
    for _ in range(quota):
        for context in prior:
            pool=[i for i in range(m)if contexts[i]==context and i not in chosen];require(pool,'prior eligible source inventory exhausted')
            if method=='bounded':rows,upper=v1._top(S,known,top_k)
            before=v1.utility(current,start,penalty);values=[]
            for j in pool:
                if method=='bounded':marg,c,f,w=v1._bounded_candidate(S,x,j,rows,upper,ext);cert+=c;fall+=f;work+=w
                elif method=='dense':marg=v1._margin(S+v1._delta(x,j),y);work+=n*v
                else:
                    e=x.errors[j];a=x.coefficients[j];g=x.gains[j];d=g[0]*(a[0,:,None]*e[0,known])+g[1]*(a[1,:,None]*e[1,known]);marg=v1._margin(S[:,known]+d,np.searchsorted(known,y));work+=n*len(known)
                total+=n*v;values.append((v1.utility(marg,start,penalty),x.candidate_sources[j],j,marg))
            u,s,j,marg=min(values,key=lambda q:(-q[0],q[1]));S=S+v1._delta(x,j)
            check=shortlist_margin(S)if method=='shortlist'else(v1._margin(S,y)if method=='dense'else v1._fast_margin(S,y));require(np.array_equal(marg,check),'whole-matrix selected forecast exact shadow');current=check;chosen.append(j);recs.append(dict(source=s,utility_gain=u-before,utility=u,margin_sha=v1._shape_pin(marg)))
    require(pins=={k:v1._shape_pin(a)for k,a in arrays},'forecast input changed during computation')
    return dict(method=method,baseline_kind=x.baseline_kind,projector_sha=x.projector_sha,probe_count=n,eligible_candidate_count=m,probe_sources=x.probe_sources,candidate_sources=x.candidate_sources,missing_STOP_probes=x.missing_STOP,probe_receipt_shas=x.probe_receipt_shas,candidate_receipt_shas=x.candidate_receipt_shas,prior=prior,quota=quota,dose=dose,vocab=v,known_cols=len(known),chosen=[x.candidate_sources[j]for j in chosen],receipts=recs,before=start.tolist(),after=current.tolist(),objective=v1.utility(current,start,penalty)-v1.utility(start,start,penalty),certified_rows=cert,fallback_rows=fall,score_cell_evaluations=work,dense_candidate_cells=total,logical_allocation_bound=estimate,input_sha=pins,authority=False,execution_permitted=False)
