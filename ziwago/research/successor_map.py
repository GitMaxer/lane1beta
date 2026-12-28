"""V.20 learned successor features and native observational verification.

Learn only from explicit, live, current, uniquely adjacent observed native
CA3 populations. A prediction is a feature proposal, not a fact or output.
Verification can accept only a separately recalled current next episode
with matching actual chronology; it never creates or injects recall.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import torch
from ziwago.memory.hippocampus import _episode_chronology,_chronology_key,_chronology_conflicts,_provenance_adjacent
from ziwago.organism.trainer_handoff import data_sha256
from .memory import VersionLedger
from .native_revision import NativeRevisionJournal,owner_sha256
from .versioned_routes import capture_native_version_binding


def _index(owner,journal,valid_at,known_at):
    journal.validate_owner(owner);h=owner.episodic;ledger=VersionLedger()
    for r in journal.versions:ledger.append(r)
    resident={ep[5]['dht_episode_id']:ep for ep in h.episodes if len(ep)>5 and isinstance(ep[5],dict) and type(ep[5].get('dht_episode_id')) is int}
    active={}
    for r,b in zip(journal.versions,journal.bindings,strict=True):
        res=ledger.lookup(r.semantic_key,valid_at=valid_at,known_at=known_at)
        if res['status']=='current' and res['version_ids']==(r.version_id,):active[b.native_episode_id]=(r,b,resident[b.native_episode_id])
    all_ch=[_episode_chronology(ep) for ep in h.episodes];counts=Counter(_chronology_key(c) for c in all_ch if c is not None)
    return active,counts,_chronology_conflicts(all_ch)


def _feature(owner,ep):
    if not owner.episodic._has_informative_ca3_pattern(ep[2]):raise ValueError('uninformative native CA3 population')
    x=owner.episodic._binarize(ep[2]).detach().cpu().double().flatten()
    if x.numel()!=owner.episodic.cfg.n_ca3 or not bool(((x==-1)|(x==1)).all()):raise ValueError('invalid native bipolar feature')
    return x


@dataclass(frozen=True)
class ObservedSuccessorMap:
    journal_sha256:str;valid_at:int;known_at:int;train_lineages:tuple
    edges:tuple;source_features:torch.Tensor;target_features:torch.Tensor;ridge:torch.Tensor
    permutation:torch.Tensor;signs:torch.Tensor;permutation_valid:bool
    def sha256(self):return data_sha256(vars(self))


@torch.no_grad()
def fit_successor_map(owner,journal,*,train_lineages,valid_at,known_at):
    if (type(journal) is not NativeRevisionJournal or type(train_lineages) is not tuple or not train_lineages
            or len(set(train_lineages))!=len(train_lineages) or any(type(x) is not tuple or len(x)!=2 for x in train_lineages)):
        raise ValueError('explicit disjoint calibration lineages required')
    before=owner_sha256(owner);active,counts,conflicts=_index(owner,journal,valid_at,known_at);by={};edges=[];xs=[];ys=[]
    for eid,(r,b,ep) in active.items():
        ch=_episode_chronology(ep);key=_chronology_key(ch);by[key]=(eid,r,b,ep,ch)
    admitted=set()
    for key,(eid,r,b,ep,ch) in sorted(by.items()):
        if key[:2] not in train_lineages:continue
        nxt=by.get((*key[:2],key[2]+1))
        if nxt is None:continue
        tid,trow,tbinding,tep,tch=nxt
        if r.semantic_key[2]!=trow.semantic_key[2] or not _provenance_adjacent(ch,tch,1,counts,conflicts):continue
        xs.append(_feature(owner,ep));ys.append(_feature(owner,tep));edges.append((eid,tid));admitted.add(key[:2])
    if admitted!=set(train_lineages) or not edges:raise ValueError('calibration lineage has no eligible native adjacency')
    x=torch.stack(xs);y=torch.stack(ys);ridge=torch.linalg.solve(x.T@x+.1*torch.eye(x.shape[1],dtype=x.dtype),x.T@y)
    # Sparse signed coordinate map learned from witnessed feature pairs only.
    c=x.T@y/len(x);values,indices=torch.topk(c.abs(),2,dim=0);p=indices[0];signs=c[p,torch.arange(x.shape[1])].sign()
    valid=bool(len(set(p.tolist()))==x.shape[1] and ((values[0]-values[1])>=.25).all() and (values[0]>=.5).all())
    result=ObservedSuccessorMap(journal.sha256(),valid_at,known_at,train_lineages,tuple(edges),x,y,ridge,p,signs,valid)
    if owner_sha256(owner)!=before:raise RuntimeError('successor fit changed native owner')
    return result


@torch.no_grad()
def predict_successor(owner,journal,model,*,expected_model_sha256,source_key,source_recalled,arm):
    if (type(model) is not ObservedSuccessorMap or model.sha256()!=expected_model_sha256 or journal.sha256()!=model.journal_sha256
            or arm not in ('nearest','ridge','signed_coordinate')):raise ValueError('stale successor model or arm')
    report=journal.route(source_key,valid_at=model.valid_at,known_at=model.known_at).report(owner.episodic,source_recalled)
    if report['status']!='eligible_recalled_version':return dict(status='source_not_recalled_or_current',feature=None,release_permitted=False)
    eid=report['selected_episode_id'];active,_,_=_index(owner,journal,model.valid_at,model.known_at);r,b,ep=active[eid]
    if (b.source_sha256,b.trajectory_id) in model.train_lineages:raise ValueError('heldout successor query leaked calibration lineage')
    x=_feature(owner,ep)
    if arm=='nearest':pred=model.target_features[int((model.source_features@x).argmax())].clone()
    elif arm=='ridge':pred=(x@model.ridge).sign()
    elif not model.permutation_valid:return dict(status='ambiguous_coordinate_map',feature=None,release_permitted=False)
    else:pred=x[model.permutation]*model.signs
    return dict(status='feature_proposal',feature=pred,source_native_id=eid,feature_sha256=data_sha256(pred),release_permitted=False)


@torch.no_grad()
def verify_successor(owner,journal,model,*,expected_model_sha256,source_key,source_recalled,arm,proposal,target_recalled,remaining_checks):
    if type(remaining_checks) is not int or remaining_checks<0:raise ValueError('invalid verification budget')
    if remaining_checks==0:return dict(status='budget_exhausted',selected_episode_id=None,checks=0,release_permitted=False)
    if type(target_recalled) not in (tuple,list) or any(type(i) is not int for i in target_recalled) or len(set(target_recalled))!=len(target_recalled):raise ValueError('invalid separately observed native recall')
    exact=predict_successor(owner,journal,model,expected_model_sha256=expected_model_sha256,source_key=source_key,source_recalled=source_recalled,arm=arm)
    if data_sha256(exact)!=data_sha256(proposal):raise ValueError('altered successor proposal')
    if exact['status']!='feature_proposal':return dict(status=exact['status'],selected_episode_id=None,checks=0,release_permitted=False)
    active,counts,conflicts=_index(owner,journal,model.valid_at,model.known_at);source=active[exact['source_native_id']];pred=exact['feature'];scores=[]
    for eid in target_recalled:
        if eid not in active or active[eid][0].semantic_key[2]!=source[0].semantic_key[2]:continue
        try:f=_feature(owner,active[eid][2])
        except ValueError:continue
        similarity=float(torch.nn.functional.cosine_similarity(pred[None],f[None]))
        scores.append((similarity,eid))
    scores.sort(reverse=True);top=scores[0] if scores else None
    if top is None or top[0]<.9 or (len(scores)>1 and top[0]-scores[1][0]<.1):status='no_unique_native_feature_match';selected=None
    elif not _provenance_adjacent(_episode_chronology(source[2]),_episode_chronology(active[top[1]][2]),1,counts,conflicts):status='match_not_observed_successor';selected=None
    else:status='verified_observed_successor';selected=top[1]
    return dict(status=status,selected_episode_id=selected,checks=1,native_candidates=len(scores),top_cosine=top[0] if top else None,release_permitted=False)
