"""Frozen actual-native read geometry; no installation or generation masks.

R13 synthetic grammar with exact same-owner read receipts. All inference
scores here are read-only offline matrix products over all registered columns.
Pair/convex certificates are necessary bounds, never evidence of live transfer.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import numpy as np
import torch

from tools.probes.nightlab_round13_teacher_alignment import (
    cases, owner, capture, fit_ridge, metrics, WORDS, ENTITIES, EOS, VOCAB)
from tools.probes.role_family_margin_hull import role_family_margin_hull
from tools.probes.sll_margin_certificate import margin_infeasibility_witness
from ziwago.organism.trainer_handoff import data_sha256, _weights_valid

# Handoff normalization permits 1 +/- (2e-4 + 2e-5). Use the relaxed
# upper cap rather than incorrectly declaring ideal norm 1 a necessary bound.
CAP=1.0002201
MARGINS=(.1,.25,.5,1.)
CONTENT=tuple(WORDS[e] for e in ENTITIES)


def _checked_geometry(x,y):
    # Do not silently coerce malformed float labels into token IDs.
    x=np.asarray(x);y=np.asarray(y)
    if (x.ndim!=2 or not x.shape[0] or not x.shape[1] or x.dtype.kind!='f'
            or not np.isfinite(x).all() or y.dtype.kind not in 'iu'
            or y.shape!=(len(x),) or not set(y.tolist())<=set((*CONTENT,EOS))):
        raise ValueError('invalid declared content/EOS geometry')
    return x.astype(np.float64,copy=False),y.astype(np.int64,copy=False)


def pair_geometry(x,y,*,cap=CAP,required=.1):
    """Two-column ball relaxation on captured, independently labeled rows.

    With signed vectors z_i, any feasible w_a,w_b has
      min_i z_i·(w_a-w_b) <= ||sum alpha_i z_i|| * 2 cap.
    Recheck the returned alpha witness independently in original coordinates.
    """
    x,y=_checked_geometry(x,y)
    results=[]
    for a,b in itertools.combinations(sorted(set(y.tolist())),2):
        select=np.flatnonzero((y==a)|(y==b))
        signed=np.where(y[select]==a,1,-1)
        r=role_family_margin_hull(x[select],signed,required_margin=required,
            column_norm_cap=cap,unambiguous_targets_declared=True,max_iterations=256)
        alpha=np.zeros(len(select))
        for item in r['support']:alpha[item['position_index']]=item['weight']
        if not (np.all(alpha>=0) and np.isclose(alpha.sum(),1.,atol=1e-12,rtol=0)):
            raise RuntimeError('invalid simplex witness')
        bound=2*cap*np.linalg.norm(alpha@(x[select]*signed[:,None]))
        if not math.isclose(float(bound),r['unbuffered_upper_bound'],rel_tol=1e-10,abs_tol=1e-10):
            raise RuntimeError('independent pair witness mismatch')
        proposed=np.asarray(r['relaxed_column_difference'])
        margins=(x[select]*signed[:,None])@proposed
        if not math.isclose(float(margins.min()),r['unbuffered_lower_bound'],rel_tol=1e-10,abs_tol=1e-10):
            raise RuntimeError('relaxed direction witness mismatch')
        results.append({'tokens':[a,b],'positions':select.tolist(),'pair_type':'content_vs_eos' if EOS in (a,b) else 'content_vs_content',
            'lower':r['relaxed_lower_bound'],'upper':r['relaxed_upper_bound'],'gap':r['gap'],
            'numerical_guard':r['numerical_guard'],'reference_status':r['status'],
            'infeasible_at':[m for m in MARGINS if r['relaxed_upper_bound']<m],
            'witness_at':[m for m in MARGINS if r['relaxed_lower_bound']>=m],
            'support':r['support'],'independently_rechecked':True})
    return results


def constraints(y,selection='full'):
    """Explicit target/foil rows; never modify native scoring vocabulary."""
    pos=[];targets=[];foils=[]
    for i, t in enumerate(y.tolist()):
        if selection=='content_pair':
            if t==EOS:continue
            columns=CONTENT
        elif selection=='content_all':
            if t==EOS:continue
            columns=range(VOCAB)
        elif selection=='full':columns=range(VOCAB)
        else:raise ValueError('unknown diagnostic constraint subset')
        for z in columns:
            if z==t:continue
            pos.append(i);targets.append(t);foils.append(z)
    return tuple(np.asarray(z,dtype=np.int64) for z in (pos,targets,foils))


def joint_certificate(x,y,w,*,selection='full',radius=1.,required=.1,mutable=None,pair_witness=None):
    """Use existing numerical dual support probe then independent witness check."""
    x,y=_checked_geometry(x,y);w=np.asarray(w)
    if w.shape!=(x.shape[1],VOCAB) or w.dtype.kind!='f' or not np.isfinite(w).all():
        raise ValueError('invalid complete native projector geometry')
    w=w.astype(np.float64,copy=False)
    p,t,f=constraints(y,selection)
    result=margin_infeasibility_witness(x,w,p,t,f,required,radius=radius,
        column_norm_cap=CAP,mutable_columns=mutable,iterations=12)
    search_status=result['status'];source='generic_search'
    if pair_witness is not None:
        # A two-column convex-hull simplex is also a valid sparse simplex on
        # the full multiclass constraints: embed only the observed pair's
        # target/foil rows. This preserves the stronger pair certificate the
        # generic high-dimensional search can miss.
        a,b=pair_witness['tokens'];ix=pair_witness['positions']
        lookup={(int(i),int(j),int(k)):q for q,(i,j,k) in enumerate(zip(p,t,f))}
        lifted=np.zeros(len(p))
        for item in pair_witness['support']:
            i=ix[item['position_index']];target=int(y[i]);other=b if target==a else a
            if target not in (a,b) or (i,target,other) not in lookup:
                raise ValueError('pair witness outside declared joint constraints')
            lifted[lookup[i,target,other]]+=item['weight']
        if not (np.all(lifted>=0) and np.isclose(lifted.sum(),1.,atol=1e-12,rtol=0)):
            raise ValueError('invalid lifted pair simplex')
        stronger=margin_infeasibility_witness(x,w,p,t,f,required,radius=radius,
            column_norm_cap=CAP,mutable_columns=mutable,iterations=0,witness=lifted)
        if stronger['witness']['raw_gap']>result['witness']['raw_gap']:
            result=stronger;source='lifted_pair_simplex'
    witness=result['witness'];lam=np.asarray(witness['lambda'])
    recheck=margin_infeasibility_witness(x,w,p,t,f,required,radius=radius,
        column_norm_cap=CAP,mutable_columns=mutable,iterations=0,witness=lam)
    if not math.isclose(recheck['witness']['raw_gap'],witness['raw_gap'],rel_tol=1e-9,abs_tol=1e-9):
        raise RuntimeError('independent certificate recheck mismatch')
    # Independently recompute the full gradient and each column-ball support.
    g=np.zeros_like(w)
    np.add.at(g.T,t,(lam[:,None]*x[p]));np.add.at(g.T,f,-(lam[:,None]*x[p]))
    if mutable is not None:g[:,~mutable]=0
    base_margin=(x[p]*(w[:,t]-w[:,f]).T).sum(1)
    support=CAP*np.linalg.norm(g,axis=0).sum()-(g*w).sum()
    frob=radius*np.linalg.norm(g)
    upper=float(lam@base_margin+min(support,frob))
    if not math.isclose(float(support),witness['support_upper_bounds']['column_cap'],rel_tol=1e-9,abs_tol=1e-9):
        raise RuntimeError('independent joint support mismatch')
    if not math.isclose(float(frob),witness['support_upper_bounds']['frobenius'],rel_tol=1e-9,abs_tol=1e-9):
        raise RuntimeError('independent delta support mismatch')
    return {'selection':selection,'required_margin':required,'final_delta_radius':radius,
        'mutable_columns':None if mutable is None else np.flatnonzero(mutable).tolist(),
        'status':result['status'],'generic_search_status':search_status,'witness_source':source,'constraints':len(p),'absolute_common_margin_upper':upper+result['numerical_tolerance'],
        'column_ball_only_upper':float(lam@base_margin+support)+result['numerical_tolerance'],
        'raw_gap':witness['raw_gap'],'numerical_tolerance':result['numerical_tolerance'],
        'support_active_bound':witness['active_bound'],
        'weighted_baseline_margin':witness['weighted_baseline_margin'],'independently_rechecked':True,
        'nonzero_lambda':[{'position':int(p[i]),'target':int(t[i]),'foil':int(f[i]),'weight':float(lam[i])}
                          for i in np.flatnonzero(lam)],
        'release_permitted':False}


def normalized_candidate(base,train_x,train_y,*,include_eos):
    """Train-only ridge, materialize only touched columns on native sphere.

    No optimization or normalization of untouched original vocabulary.
    All columns remain real and all are evaluated in offline scores.
    """
    if type(include_eos) is not bool:raise ValueError('explicit EOS training policy')
    selected=torch.ones_like(train_y,dtype=torch.bool) if include_eos else (train_y!=EOS)
    x,y=train_x[selected],train_y[selected]
    if not len(y) or bool((y==EOS).all()):raise ValueError('content observations required')
    ridge=fit_ridge(x,y)
    touched=sorted(set(y.tolist()))
    candidate=base.detach().clone()
    vectors=ridge[:,touched].to(base)
    norms=vectors.norm(dim=0,keepdim=True)
    if not torch.isfinite(vectors).all() or bool((norms<=1e-12).any()):
        raise RuntimeError('degenerate materialized column')
    candidate[:,touched]=vectors/norms
    untouched=[i for i in range(base.shape[1]) if i not in touched]
    assert torch.equal(candidate[:,untouched],base[:,untouched])
    # Exact existing tensor adapter (not an installation or slot admission).
    _weights_valid({'projector':base},{'projector':candidate},
                   {'projector':{'kind':'projector','token_ids':list(range(base.shape[1]))}})
    return candidate,touched


def score_report(x,y,pos,eventful,weights):
    scores=x@weights
    report=metrics(scores,y,pos,eventful)
    selected=scores.gather(1,y[:,None]).flatten()
    other=scores.clone();other.scatter_(1,y[:,None],float('-inf'))
    full_margin=selected-other.max(1).values
    report['scores_sha']=data_sha256(scores)
    for name,p in [('content',0),('termination',1)]:
        m=full_margin[(pos==p)&eventful]
        report[name]['minimum_full_margin']=float(m.min()) if len(m) else None
        report[name]['margin_pass_counts']={str(v):int((m>=v).sum()) for v in MARGINS}
    # Geometry-only restricted comparisons, explicitly not inference.
    content=pos==0;termination=pos==1
    cc=scores[content][:,list(CONTENT)]
    cy=torch.tensor([CONTENT.index(int(t)) for t in y[content]])
    picked=cc.gather(1,cy[:,None]).flatten()
    other=cc.clone();other.scatter_(1,cy[:,None],float('-inf'))
    report['content_pair_comparison_only']={
        'top1':int((cc.argmax(1)==cy).sum()),'total':len(cy),
        'minimum_margin':float((picked-other.max(1).values).min())}
    report['content_vs_true_eos_only']={
        'correct_content_over_eos':int((scores[content].gather(1,y[content,None]).flatten()>scores[content,EOS]).sum()),
        'minimum_content_minus_eos':float((scores[content].gather(1,y[content,None]).flatten()-scores[content,EOS]).min()),
        'correct_eos_over_all_content':int((scores[termination,EOS]>scores[termination][:,list(CONTENT)].max(1).values).sum()),
        'minimum_eos_minus_content':float((scores[termination,EOS]-scores[termination][:,list(CONTENT)].max(1).values).min())}
    return report


def run(seed=19):
    core=owner(seed);before=data_sha256(core.export_runtime_state());loop=core.spiking_language_loop
    base=loop.w_projector.detach().clone().cpu()
    assert base.shape==(516,VOCAB)
    assert float(base.norm(dim=0).max())<=CAP and bool((base.norm(dim=0)>0).all())
    records=[]
    for c in cases():
        plain,_,plain_sha=capture(core,c,False);aligned,_,aligned_sha=capture(core,c,True)
        assert before==plain_sha==aligned_sha
        for p,(a,b) in enumerate(zip(plain,aligned)):
            assert a['prefix']==b['prefix']==(() if p==0 else (WORDS[c.response],))
            assert a['eventful'] and b['eventful']
            records.append({'family':c.family,'split':c.split,'role':c.role,'position':p,
                            'target':WORDS[c.response] if p==0 else EOS,'plain':a,'aligned':b})
    assert data_sha256(core.export_runtime_state())==before
    assert torch.equal(base,loop.w_projector.cpu())
    results={}
    for arm in ('plain','aligned'):
        def tensors(s):
            rows=[r for r in records if r['split']==s]
            x=torch.stack([r[arm]['read'] for r in rows]);y=torch.tensor([r['target'] for r in rows])
            pos=torch.tensor([r['position'] for r in rows]);event=torch.tensor([r[arm]['eventful'] for r in rows])
            assert all(torch.equal(x[i]@base,r[arm]['logits']) for i,r in enumerate(rows))
            return x,y,pos,event
        train=tensors('train');dev=tensors('dev')
        assert {r['family'] for r in records if r['split']=='train'}.isdisjoint({r['family'] for r in records if r['split']=='dev'})
        fit={}
        for name,include_eos in [('content_only',False),('content_and_true_eos',True)]:
            candidate,touched=normalized_candidate(base,train[0],train[1],include_eos=include_eos)
            fit[name]={'touched':touched,'untouched':VOCAB-len(touched),
                'candidate_sha':data_sha256(candidate),'final_delta_frobenius':float((candidate-base).double().norm()),
                'max_unit_norm_error':float((candidate.norm(dim=0)-1).abs().max()),
                'train':score_report(*train,candidate),'dev':score_report(*dev,candidate)}
        geometry={}
        for name,rs in [('train',train),('dev',dev)]:
            x,y,p,e=rs
            pairs=pair_geometry(x.numpy(),y.numpy())
            # Every actually materialized pair margin must lie below necessary
            # pair ceiling, even when candidate has not achieved all margins.
            for k,include in [('content_only',False),('content_and_true_eos',True)]:
                candidate,_=normalized_candidate(base,train[0],train[1],include_eos=include)
                for pair in pairs:
                    a,b=pair['tokens'];ix=pair['positions']
                    xx=x[ix].double();yy=y[ix];sign=torch.where(yy==a,1.,-1.).double()
                    actual=float(((xx@(candidate[:,a]-candidate[:,b]).double())*sign).min())
                    if actual>pair['upper']+1e-7:raise RuntimeError('materialized pair exceeds verified ceiling')
                    pair.setdefault('materialized_min_margin',{})[k]=actual
            # Radius 1.0 is a declared diagnostic budget, not an accepted
            # deployment trust region. All registered columns are considered.
            # Broad radius covers every possible column-ball candidate delta.
            wide=float(CAP*math.sqrt(VOCAB)+base.double().norm())+1e-8
            certs=[joint_certificate(x,y,base,selection=sel,radius=rad,required=.1,
                        pair_witness=min((p for p in pairs if sel!='content_pair'
                                          or p['pair_type']=='content_vs_content'),key=lambda p:p['upper']))
                   for sel,rad in [('content_pair',wide),('full',wide),('full',1.)]]
            geometry[name]={'positions':len(y),'read_rank':int(torch.linalg.matrix_rank(x.double())),
                'singular_values':torch.linalg.svdvals(x.double()).tolist(),
                'pair_geometry':pairs,'minimum_content_pair_upper':min(p['upper'] for p in pairs if p['pair_type']=='content_vs_content'),
                'minimum_content_eos_upper':min(p['upper'] for p in pairs if p['pair_type']=='content_vs_eos'),
                'joint':certs}
        results[arm]={'native':{'train':score_report(*train,base),'dev':score_report(*dev,base)},
                      'offline_normalized':fit,'geometry':geometry}
    assert data_sha256(core.export_runtime_state())==before
    return {'seed':seed,'raw_anchor':before,'raw_restored':data_sha256(core.export_runtime_state()),
        'native_projector_sha':data_sha256(base),'native_data_sha':data_sha256(records),
        'case_count':len(cases()),'positions_per_arm':len(records),
        'family_splits':{s:sorted({r['family'] for r in records if r['split']==s}) for s in ('train','dev')},
        'column_norm_cap':CAP,'results':results,'scope':'fixed read, numerical necessary bounds, no live installation or inference alteration'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=19);args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.seed),sort_keys=True,allow_nan=False))
