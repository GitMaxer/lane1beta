"""V35 disjoint calibration-reserve veto for sparse native parity proposals."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .successor_map import ObservedSuccessorMap,_index
from .algebraic_successor import AlgebraicSuccessor,propose_algebraic,verify_algebraic,_bipolar


@dataclass(frozen=True)
class CalibratedSparse:
    candidate: AlgebraicSuccessor
    reserve_sha256: str
    fit_correlations: torch.Tensor
    fit_gaps: torch.Tensor
    validation_accuracy: torch.Tensor
    reserve_lineages: tuple

    def sha256(self):return data_sha256(dict(candidate=self.candidate.sha256(),reserve=self.reserve_sha256,
        fit=self.fit_correlations,gaps=self.fit_gaps,validation=self.validation_accuracy,lineages=self.reserve_lineages))


@torch.no_grad()
def fit_calibrated_sparse(base,reserve):
    if (type(base) is not ObservedSuccessorMap or type(reserve) is not ObservedSuccessorMap
            or base.journal_sha256!=reserve.journal_sha256 or base.valid_at!=reserve.valid_at or base.known_at!=reserve.known_at
            or set(base.train_lineages)&set(reserve.train_lineages)
            or set(base.edges)&set(reserve.edges)):
        raise ValueError("distinct current native calibration reserve required")
    x,y=_bipolar(base.source_features,base.target_features)
    vx,vy=_bipolar(reserve.source_features,reserve.target_features)
    if x.shape[1]!=vx.shape[1] or len(x)<20 or len(vx)<10:
        raise ValueError("bounded calibrated sample sufficiency required")
    n=x.shape[1];pair=torch.triu_indices(n,n,offset=1)
    terms=torch.cat((x,x[:,pair[0]]*x[:,pair[1]]),dim=1);c=terms.T@y/len(x)
    values,index=torch.topk(c.abs(),2,dim=0);ix=index[0]
    first=torch.where(ix<n,ix,pair[0,(ix-n).clamp(min=0)])
    second=torch.where(ix<n,torch.full_like(ix,-1),pair[1,(ix-n).clamp(min=0)])
    signs=c[ix,torch.arange(n)].sign().to(torch.int8)
    pred=vx[:,first]*torch.where(second>=0,vx[:,second.clamp_min(0)],1.)*signs
    accuracy=(pred==vy).double().mean(0);gaps=values[0]-values[1]
    # Predeclared permissive fit / strict independent reserve thresholds.
    # Require every output coordinate; no heldout target or tuning.
    valid=(values[0]>=.65)&(gaps>=.10)&(accuracy>=.95)
    candidate=AlgebraicSuccessor(base.sha256(),first,second,signs,valid,torch.empty(0,n,dtype=torch.bool),0,False)
    return CalibratedSparse(candidate,reserve.sha256(),values[0],gaps,accuracy,reserve.train_lineages)


@torch.no_grad()
def propose_calibrated(owner,journal,base,reserve,model,*,expected_sha256,source_key,source_recalled):
    if (type(base) is not ObservedSuccessorMap or type(reserve) is not ObservedSuccessorMap
            or type(model) is not CalibratedSparse or model.sha256()!=expected_sha256 or model.reserve_sha256!=reserve.sha256()
            or model.candidate.base_sha256!=base.sha256() or model.reserve_lineages!=reserve.train_lineages):
        raise ValueError("stale calibrated model or reserve")
    report=journal.route(source_key,valid_at=base.valid_at,known_at=base.known_at).report(owner.episodic,source_recalled)
    if report["status"]=="eligible_recalled_version":
        active,_,_=_index(owner,journal,base.valid_at,base.known_at)
        _,binding,_=active[report["selected_episode_id"]]
        if (binding.source_sha256,binding.trajectory_id) in model.reserve_lineages:
            raise ValueError("reserve lineage leaked")
    return propose_algebraic(owner,journal,base,model.candidate,expected_sha256=model.candidate.sha256(),source_key=source_key,
                             source_recalled=source_recalled,arm="sparse")


@torch.no_grad()
def verify_calibrated(owner,journal,base,reserve,model,*,proposal,target_recalled,remaining_checks,**query):
    if type(remaining_checks) is not int or remaining_checks<0:raise ValueError("invalid verification budget")
    if remaining_checks==0:return dict(status="budget_exhausted",selected_episode_id=None)
    actual=propose_calibrated(owner,journal,base,reserve,model,**query)
    if data_sha256(actual)!=data_sha256(proposal):raise ValueError("altered calibrated proposal")
    return verify_algebraic(owner,journal,base,model.candidate,proposal=proposal,target_recalled=target_recalled,
                            remaining_checks=remaining_checks,source_key=query["source_key"],source_recalled=query["source_recalled"],
                            expected_sha256=model.candidate.sha256(),arm="sparse")
