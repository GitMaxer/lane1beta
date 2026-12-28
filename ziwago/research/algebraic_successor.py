"""V26 sparse multiplicative and GF(2) successor proposals, detached.

Fit only the actual V20 calibration matrix extracted from current
chronology-adjacent native CA3 episodes; exact fit is not general truth.
Separate actual next native observation required for verification.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.hippocampus import _episode_chronology,_provenance_adjacent
from .successor_map import ObservedSuccessorMap,_index,_feature


def _bipolar(x,y):
    if (not isinstance(x,torch.Tensor) or not isinstance(y,torch.Tensor)
            or x.ndim!=2 or y.shape!=x.shape or not 1<=len(x)<=256
            or not 2<=x.shape[1]<=128 or x.device.type!="cpu" or y.device.type!="cpu"
            or not ((x==1)|(x==-1)).all() or not ((y==1)|(y==-1)).all()):
        raise ValueError("bounded aligned bipolar observations required")
    return x.double(),y.double()


def sparse_monomials(x,y):
    """Select unique exact unary/pair monomial per output on training only."""
    x,y=_bipolar(x,y);n=x.shape[1]
    pair=torch.triu_indices(n,n,offset=1)
    terms=torch.cat((x,x[:,pair[0]]*x[:,pair[1]]),dim=1)
    c=terms.T@y/len(x)
    values,index=torch.topk(c.abs(),2,dim=0)
    # Strict exact +/-1 correlation, with independent 0.15 gap over
    # runner-up. Entire vector is withheld if any coordinate ambiguous.
    valid=(values[0]==1.)&((values[0]-values[1])>=.15)
    ix=index[0]
    first=torch.where(ix<n,ix,pair[0,(ix-n).clamp(min=0)])
    second=torch.where(ix<n,torch.full_like(ix,-1),pair[1,(ix-n).clamp(min=0)])
    signs=c[ix,torch.arange(n)].sign().to(torch.int8)
    return first,second,signs,valid


def gf2_affine(x,y):
    """Exact binary row reduction with explicit bias, reject underdetermined."""
    x,y=_bipolar(x,y);n=x.shape[1]
    a=torch.cat(((x==1),torch.ones(len(x),1,dtype=torch.bool),(y==1)),dim=1)
    rank=0
    for col in range(n+1):
        ids=torch.where(a[rank:,col])[0]
        if len(ids)==0:continue
        pos=rank+int(ids[0]);tmp=a[rank].clone();a[rank]=a[pos];a[pos]=tmp
        rows=a[:,col].clone();rows[rank]=False
        a[rows]^=a[rank]
        rank+=1
        if rank==len(a):break
    inconsistent=bool(((~a[:,:n+1].any(1))&a[:,n+1:].any(1)).any())
    full=rank==n+1 and not inconsistent
    return a[:n+1,n+1:].clone() if full else torch.empty(0,n,dtype=torch.bool),rank,inconsistent


@dataclass(frozen=True)
class AlgebraicSuccessor:
    base_sha256:str
    first:torch.Tensor
    second:torch.Tensor
    signs:torch.Tensor
    sparse_valid:torch.Tensor
    gf2_weights:torch.Tensor
    rank:int
    inconsistent:bool

    def sha256(self):return data_sha256(vars(self))


def fit_algebraic(base):
    if type(base) is not ObservedSuccessorMap:raise ValueError("native calibration inventory required")
    x,y=base.source_features,base.target_features
    i,j,s,valid=sparse_monomials(x,y)
    w,rank,inconsistent=gf2_affine(x,y)
    return AlgebraicSuccessor(base.sha256(),i,j,s,valid,w,rank,inconsistent)


@torch.no_grad()
def propose_algebraic(owner,journal,base,model,*,expected_sha256,source_key,source_recalled,arm):
    if (type(base) is not ObservedSuccessorMap or type(model) is not AlgebraicSuccessor
            or base.sha256()!=model.base_sha256 or model.sha256()!=expected_sha256
            or journal.sha256()!=base.journal_sha256 or arm not in ("sparse","gf2")):
        raise ValueError("stale or foreign algebraic receipt")
    report=journal.route(source_key,valid_at=base.valid_at,known_at=base.known_at).report(owner.episodic,source_recalled)
    if report["status"]!="eligible_recalled_version":
        return dict(status="source_not_recalled_or_current",feature=None,release_permitted=False)
    eid=report["selected_episode_id"];active,_,_=_index(owner,journal,base.valid_at,base.known_at);_,binding,ep=active[eid]
    if (binding.source_sha256,binding.trajectory_id) in base.train_lineages:raise ValueError("calibration lineage leaked")
    x=_feature(owner,ep)
    if arm=="sparse":
        if not bool(model.sparse_valid.all()):
            return dict(status="ambiguous_sparse_map",feature=None,release_permitted=False)
        pred=x[model.first]*torch.where(model.second>=0,x[model.second.clamp_min(0)],1.)*model.signs
    else:
        if model.rank!=len(x)+1 or model.inconsistent:
            return dict(status="underdetermined_or_inconsistent_gf2",feature=None,release_permitted=False)
        bits=torch.cat((x==1,torch.ones(1,dtype=torch.bool)))
        pred=2*((bits.long()@model.gf2_weights.long())%2).double()-1
    return dict(status="feature_proposal",feature=pred,feature_sha256=data_sha256(pred),source_native_id=eid,release_permitted=False)


@torch.no_grad()
def verify_algebraic(owner,journal,base,model,*,proposal,target_recalled,remaining_checks,**query):
    if type(remaining_checks) is not int or remaining_checks<0:raise ValueError("invalid verification budget")
    if remaining_checks==0:return dict(status="budget_exhausted",selected_episode_id=None)
    if type(target_recalled) not in (tuple,list) or any(type(i) is not int for i in target_recalled) or len(set(target_recalled))!=len(target_recalled):
        raise ValueError("separate native recall required")
    exact=propose_algebraic(owner,journal,base,model,**query)
    if data_sha256(exact)!=data_sha256(proposal):raise ValueError("altered proposal")
    if exact["feature"] is None:return dict(status=exact["status"],selected_episode_id=None)
    active,counts,conflicts=_index(owner,journal,base.valid_at,base.known_at)
    source=active[exact["source_native_id"]];pred=exact["feature"];scores=[]
    for eid in target_recalled:
        if eid not in active or active[eid][0].semantic_key[2]!=source[0].semantic_key[2]:continue
        f=_feature(owner,active[eid][2])
        scores.append((float(torch.nn.functional.cosine_similarity(pred[None],f[None])),eid))
    scores.sort(reverse=True)
    if not scores or scores[0][0]<.9 or (len(scores)>1 and scores[0][0]-scores[1][0]<.1):
        return dict(status="no_unique_native_feature_match",selected_episode_id=None)
    top=scores[0][1]
    if not _provenance_adjacent(_episode_chronology(source[2]),_episode_chronology(active[top][2]),1,counts,conflicts):
        return dict(status="match_not_observed_successor",selected_episode_id=None)
    return dict(status="verified_observed_successor",selected_episode_id=top)
