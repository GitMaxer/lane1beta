"""Balanced scope orientations and detached readout-interference diagnostics."""
from __future__ import annotations

from dataclasses import replace
import math
import torch

from .scope_inventory import panel as base_panel,_prompt,FAMILIAR,CROSSED,CELLS
from .native_continual import TrainingCapture,compute_projector_proposal,feature_coordinates

MODES=('note','scope')


def expanded_panel(seed):
    """Double the directed coverage while keeping effective unordered splits.

    For each original family (a,b,n) add (a,n,b); NOTE/SCOPE effective
    directed operands exchange. Labels are derived only for fixture teaching
    and scoring. No new targets enter input calibration.
    """
    ids,offsets,base=base_panel(seed);groups={}
    for (name,placement,marker),cases in base.items():
        if not (name.startswith('train') or name.startswith('seen') or name in ('development','reserve')):continue
        by={(c.family,c.mode,c.operation):c for c in cases}
        expanded=[]
        for c in cases:
            seq=replace(c.sequence,case_id=c.sequence.case_id+':orient0',family_id=c.sequence.family_id+':orient0')
            expanded.append(replace(c,family=2*c.family,sequence=seq))
        for c in cases:
            other=by[c.family,'scope' if c.mode=='note' else 'note',c.operation]
            a,b=c.operands;n=c.payload
            seq=replace(c.sequence,case_id=c.sequence.case_id+':orient1',family_id=c.sequence.family_id+':orient1',
                        prompt=_prompt(c.operation,(a,n),b,c.mode,placement,marker),target_ids=other.sequence.target_ids)
            expanded.append(replace(c,family=2*c.family+1,operands=(a,n),payload=b,sequence=seq))
        if len(expanded)!=88 or len({c.sequence.prompt for c in expanded})!=88:
            raise RuntimeError('invalid orientation expansion')
        groups[name,placement,marker]=tuple(expanded)
    sets=[]
    for name in ('train1','train2','train3','development','reserve'):
        cases=groups[name,*FAMILIAR]
        effective=lambda c:c.operands if c.mode=='note' else (c.operands[0],c.payload)
        for mode in MODES:
            directed={effective(c) for c in cases if c.mode==mode}
            if len(directed)!=22 or any(p[::-1] not in directed for p in directed):
                raise RuntimeError('incomplete directed coverage')
        sets.append({tuple(sorted(effective(c))) for c in cases})
    if len(set.union(*sets))!=sum(map(len,sets)) or len(set.union(*sets))!=55:
        raise RuntimeError('effective operand-pair leakage after expansion')
    return ids,offsets,base,groups


def matched_receipts(cases,captures,loop):
    cases=tuple(cases);captures=tuple(captures)
    if (len(cases)!=len(captures) or not cases or len({c.sequence.case_id for c in cases})!=len(cases)
            or len({r.prefill_sha256 for r in captures})!=len(captures)):
        raise ValueError('invalid physical case inventory')
    coords=feature_coordinates(loop);vocab=tuple(loop.token_ids)
    out=[]
    for case,r in zip(cases,captures,strict=True):
        if (type(r) is not TrainingCapture or r.case_id!=case.sequence.case_id
            or r.family_id!=case.sequence.family_id or r.split!=case.sequence.split
            or r.vocabulary!=vocab or r.coordinates_sha256!=coords or case.mode not in MODES
            or r.observed_positions!=len(case.sequence.target_ids)):
            raise ValueError('unbound training observation')
        if not r.eventless_positions and tuple(r.targets.tolist())!=case.sequence.target_ids:
            raise ValueError('training labels differ from observed native sequence')
        out.append((case,r))
    return tuple(out)


def fit_coverage_arms(loop,bound,*,ridge=.001):
    """Shared and mode-isolated detached readouts on common captured rows.

    The mass-only null doubles sparse objective weights, algebraically
    equivalent to halving ridge, without replay or forged observations.
    Isolated readouts are offline experimental comparators only; no
    conditional decoder is introduced into Flat.
    """
    if type(ridge) not in (int,float) or not math.isfinite(ridge) or ridge<=0:
        raise ValueError('invalid coverage ridge')
    rows=tuple(bound)
    rows=matched_receipts([c for c,_ in rows],[r for _,r in rows],loop)
    orientation_pairs={}
    for c,r in rows:
        stem,sep,suffix=c.sequence.family_id.rpartition(':orient')
        if not sep or suffix not in ('0','1') or int(suffix)!=c.family%2:
            raise ValueError('unattested orientation receipt')
        key=stem,c.mode,c.operation
        bucket=orientation_pairs.setdefault(key,set())
        if int(suffix) in bucket:raise ValueError('reused orientation receipt')
        bucket.add(int(suffix))
    sparse=[r for c,r in rows if c.family%2==0];full=[r for c,r in rows]
    if not sparse or len(full)!=2*len(sparse) or any(v!={0,1} for v in orientation_pairs.values()):
        raise ValueError('unbalanced coverage inventory')
    arms={}
    for name,subset,reg in (('shared_sparse',sparse,ridge),('shared_full',full,ridge),
                            ('shared_sparse_mass',sparse,ridge/2)):
        arms[name]={'shared':compute_projector_proposal(loop,subset,ridge=reg)['candidate']}
    for name,orientation in (('isolated_sparse',False),('isolated_full',True)):
        arms[name]={mode:compute_projector_proposal(loop,[r for c,r in rows if c.mode==mode and (orientation or c.family%2==0)],
                                                    ridge=ridge)['candidate'] for mode in MODES}
    return arms


def _matrix(rows):
    if not rows:raise ValueError('no observations')
    x=torch.cat([r.features for r in rows]).double()
    y=torch.cat([r.targets for r in rows])
    if not len(x) or not torch.isfinite(x).all():raise ValueError('no finite physical rows')
    return x,y


@torch.no_grad()
def feature_geometry(bound):
    """Native post-role decoder-coordinate geometry; not a free-speech metric."""
    xs={m:_matrix([r for c,r in bound if c.mode==m])[0] for m in MODES}
    def basis(x):
        _,s,v=torch.linalg.svd(x,full_matrices=False)
        rank=int((s>s[0]*1e-6).sum())
        energy=s.square();prob=energy/energy.sum()
        eff=float(torch.exp(-(prob[prob>0]*prob[prob>0].log()).sum()))
        q=v[:rank]
        return q,dict(event_rows=len(x),numerical_rank=rank,effective_rank=eff,
                      largest_singular=float(s[0]),smallest_retained=float(s[rank-1]))
    a,am=basis(xs['note']);b,bm=basis(xs['scope'])
    cos=torch.linalg.svdvals(a@b.T).clamp(0,1)
    overlap=float(cos.square().sum()/min(len(a),len(b)))
    mean_cos=float(torch.nn.functional.cosine_similarity(xs['note'].mean(0)[None],xs['scope'].mean(0)[None]))
    # A matched note/scope family provides real features under distinct
    # semantic modes at the same scoring positions. Exclude incomplete rows.
    by={(c.sequence.family_id,c.operation,c.mode):r for c,r in bound}
    pair_diffs=[]
    for c,r in bound:
        if c.mode!='note':continue
        other=by.get((c.sequence.family_id,c.operation,'scope'))
        if other is None or r.eventless_positions or other.eventless_positions:continue
        pair_diffs.append((r.features.double()-other.features.double()).norm(dim=1))
    first=float(torch.stack(pair_diffs)[:,0].mean()) if pair_diffs else None
    positions={}
    for pos in range(3):
        part={m:[r.features[pos].double() for c,r in bound if c.mode==m and not r.eventless_positions and len(r.features)==3]
              for m in MODES}
        if not part['note'] or not part['scope']:continue
        xa,xb=torch.stack(part['note']),torch.stack(part['scope'])
        qa,ma=basis(xa);qb,mb=basis(xb)
        positions[str(pos)]=dict(note=ma,scope=mb,subspace_overlap=float(torch.linalg.svdvals(qa@qb.T).clamp(0,1).square().sum()/min(len(qa),len(qb))))
    return dict(note=am,scope=bm,subspace_overlap=overlap,mean_feature_cosine=mean_cos,positions=positions,
                aligned_mode_pairs=len(pair_diffs),first_feature_mean_l2=first,release_permitted=False)


@torch.no_grad()
def teacher_geometry(loop,bound,arms):
    """Readout-only linear diagnostic at fixed actual captured rows.

    This is X@W in native decoder coordinates, not a reconstruction of
    native dynamic logits and not independent free generation. All full
    vocabulary columns compete; compare correct margins and flips.
    """
    vocab=list(loop.token_ids);indices={t:i for i,t in enumerate(vocab)}
    results={}
    for coverage in ('sparse','full'):
        for mode in MODES:
            rows=[r for c,r in bound if c.mode==mode and (coverage=='full' or c.family%2==0)]
            x,y=_matrix(rows);target=torch.tensor([indices[t] for t in y.tolist()],dtype=torch.long)
            def eval_w(w):
                logits=x@w.detach().double().cpu()
                expected=logits[torch.arange(len(x)),target]
                off=logits.clone();off[torch.arange(len(x)),target]=-torch.inf
                margin=expected-off.max(1).values
                correct=logits.argmax(1)==target
                return dict(rows=len(x),correct=int(correct.sum()),mean_margin=float(margin.mean()),
                            mean_nll=float((torch.logsumexp(logits,1)-expected).mean())),correct
            isolated,ic=eval_w(arms[f'isolated_{coverage}'][mode])
            shared,sc=eval_w(arms[f'shared_{coverage}']['shared'])
            result=dict(isolated=isolated,shared=shared,isolated_correct_lost_in_shared=int((ic&~sc).sum()),
                        shared_correct_gained=int((~ic&sc).sum()),release_permitted=False)
            if coverage=='sparse':
                mass,_=eval_w(arms['shared_sparse_mass']['shared']);result['mass_only']=mass
            results[f'{coverage}:{mode}']=result
    return results
