"""N4 prior stock positive and observe-acquisition twin; literal source only.

The original nine-token A schedule is used without B or any extra lesson.
Baseline qualification precedes all active GOA exposure. The existing original
codebook is a tiny controlled rubric, not a natural-language semantic claim.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json, random, subprocess
from pathlib import Path
from time import perf_counter_ns
import tempfile

import numpy as np
import torch

from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,digest,scoped_native_readout
from experiments.knowledge_core_unification.goa_orange_native.role_bridge import prepare_native_read,open_native_read
from experiments.knowledge_core_unification.goa_orange_native_counterfactual import counterfactual as n2
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession
from experiments.knowledge_core_unification.goa_orange_integration.native_selection import select_native_roles

SOURCE='ddb6de5bf909f4ea97fa8df9713c3d4ed560b523'
SEEDS=tuple(baseline.SEEDS)
ALL_KEYS=baseline.A_TRAIN+baseline.A_HELD
ROOT=Path(__file__).resolve().parents[3]
UPSTREAM=ROOT/'experiments/knowledge_core_unification/decoupled_hdc_event_readiness/baseline_verified_summary.json'


def normalized(v):
    if isinstance(v,dict):return {k:normalized(x) for k,x in v.items() if not (k.endswith('_ns') or k=='elapsed_ns')}
    if isinstance(v,(list,tuple)):return [normalized(x) for x in v]
    return v


def seal(v):return sha256(json.dumps(normalized(v),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def audit_prior():
    rows=[]
    for name in ('nkb2_coordinate','nkb3_unified'):
        p=ROOT/f'experiments/knowledge_core_unification/{name}/SOURCE_PINS.json';r=json.loads(p.read_text());exact=0;bad=[]
        for path,want in r['git_blob_sha1'].items():
            tree=subprocess.check_output(['git','ls-tree',SOURCE,'--',path],text=True).split();now=tree[2] if tree else None
            exact+=now==want
            if now!=want:bad.append(dict(path=path,want=want,actual=now))
        rows.append(dict(protocol=name,base=r['base'],exact=exact,total=len(r['git_blob_sha1']),drift=bad,
                         tokenizer_assets_qualified=False,historical_private_checkpoint_requalified=False))
    prior=json.loads(UPSTREAM.read_text())
    return dict(exact_source=SOURCE,source_pins=rows,historical_stock_A=prior['metrics']['stock']['A'],
                historical_stock_B=prior['metrics']['stock']['B'],historical_commit=prior['executed_commit'],
                upstream_receipt_sha=prior['receipt_sha256'],y575_chart_on_not_stock=True,
                y575_private_workspace_assets_available=False)


def setup(seed,root):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);q=fixture.owner(seed,root)
    q.ba44_syntax_enabled=True;q.ba44_syntax_gain=float(q.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
    q.life.cfg.ticks_per_token=4;q.life.cfg.language_full_window=True
    return q


def mapping_for(seed):return tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))


def schedule(seed):
    wave=0
    for repeat in range(baseline.EPOCHS['A']):
        for ix in np.random.default_rng(seed+repeat).permutation(len(baseline.A_TRAIN)):
            wave+=1;yield wave,int(ix),baseline.A_TRAIN[int(ix)]


def training_sig(row):
    return seal({k:row[k] for k in ('prompt','ticks','updates','dendritic_updates','hippocampal_episodes','physiology_blocked_pairs','ca3','queries','readout','physical')})


def free_sig(row):
    return seal(dict(tokens=row['tokens'],finish=row.get('finish_reason',row.get('finish')),ticks=row['ticks'],
                     ca3=row.get('ca3_query',row.get('ca3_sha')),physical=row['physical']))


@contextmanager
def observed_distribution(core):
    """Record the actual full output competition returned to stock generator."""
    old=core._language_token_distribution;had='_language_token_distribution' in core.__dict__;previous=core.__dict__.get('_language_token_distribution');rows=[]
    def wrapped(q,prefix,pos,*a,**kw):
        out=old(q,prefix,pos,*a,**kw);ids=list(map(int,out[0]));scores=out[1].detach().cpu().contiguous().numpy().copy()
        if ids!=list(baseline.VOCAB) or scores.shape!=(len(ids),) or not np.isfinite(scores).all():
            raise RuntimeError('unqualified actual registered-vocab distribution')
        event=bool(core.spiking_language_loop.last_spike_nonzero);winner=ids[int(np.argmax(scores))] if event else None
        rows.append(dict(position=int(pos),prefix=list(map(int,prefix)),ids=ids,score_values=scores.tolist(),score_sha=digest(scores),event=event,winner=winner))
        return out
    setattr(core,'_language_token_distribution',wrapped)
    try:yield rows
    finally:
        if had:setattr(core,'_language_token_distribution',previous)
        else:delattr(core,'_language_token_distribution')


def score_read(core,key):
    before=capture_native_checkpoint(core);rng=n2._pin_rng();trace=Trace.empty();t=perf_counter_ns()
    with scoped_native_readout(core,None,trace,enabled=False,disposable=True):
        with core.evaluation_context(strict_content=True):
            with n2.observed_physics(core) as (cols,frames), observed_distribution(core) as scores:
                q0=core.compute_stimulus_vec64(list(key));q,poles,_=core._prepare_language_query(baseline.prompt(key),q0,fast=True,hippocampal_learning_override=False)
                q=core._decoder_query(q,poles)
                ids,support,finish=core._synthesize_single_beam_from_weights_only(q,torch.zeros_like(q),(0,0),max_tokens=3,use_ngrams=False)
                ticks=int(core.chemistry.tick)-before.tick
                out=dict(prompt=baseline.prompt(key),tokens=list(map(int,ids)),decoded=core.decode_tokens(ids),finish=finish,ticks=ticks,
                         input_sha=digest(q0),ca3_sha=digest(q),columns=cols,frames=frames,ca3_history=trace.ca3,queries=trace.queries,
                         physical=trace.physical,scores=scores)
    assert capture_native_checkpoint(core)==before and n2._pin_rng()==rng
    baseline._check_trace(trace);out.update(elapsed_ns=perf_counter_ns()-t,rollback=True)
    return out


def evaluate(row,expected):
    # Only causal actual prefix rows; teacher/expected token enters AFTER generation.
    positive=row['tokens']==[expected] and row['finish']=='learned_eos'
    scores=row['scores'];earned=[];correct_prefix=[[],[expected]]
    for i,want in enumerate((expected,8)):
        candidates=[q for q in scores if q['position']==i and q['prefix']==correct_prefix[i] and q['event']]
        if len(candidates)!=1:
            earned.append(dict(position=i,available=False));continue
        q=candidates[0];j=q['ids'].index(want);margin=float(q['score_values'][j]-max(v for k,v in enumerate(q['score_values']) if k!=j))
        earned.append(dict(position=i,available=True,winner=q['winner'],expected=want,margin=margin,score_sha=q['score_sha']))
    physical=row['physical']
    actual_events=(len(physical)==2 and all(p['position']==i and p['ticks']>0 and p['mesh_event']
                   and sum(p['zone_spikes'])>0 and sum(p['mesh_final_zone_counts'])>0 for i,p in enumerate(physical)))
    qualified=positive and actual_events and len(scores)==2 and all(r['available'] and r['winner']==r['expected'] and r['margin']>0 for r in earned)
    return dict(expected=expected,content_exact=row['tokens']==[expected],complete=positive,qualified=qualified,actual_events=actual_events,earned=earned,
                exact_stock_response=positive,discriminative_skill_qualified=False)


def public_read(row):
    r=dict(row);r['columns']=n2._public_rows(r['columns']);r['frames']=n2._public_rows(r['frames']);return r


def prior_outputs(seed):
    history=json.loads(UPSTREAM.read_text())
    g=next(x for x in history['groups'] if x['seed']==seed and x['mode']=='stock')
    return g['weight_sha'],g['stages']['A']['evaluation_outputs']


def run_stock_owner(seed,root):
    q=setup(seed,root);mapping=mapping_for(seed)
    try:
        before=capture_native_checkpoint(q);initial_weight=fixture.weight_sha(q);training=[];ticks=0
        for wave,ix,key in schedule(seed):
            row=baseline._train_lesson(q,None,'stock',key,mapping,wave,'A');ticks+=row['ticks']
            training.append(dict(wave=wave,source=key,signature=training_sig(row),ticks=row['ticks'],updates=row['updates'],dendritic_updates=row['dendritic_updates']))
        trained=capture_native_checkpoint(q);weight=fixture.weight_sha(q)
        original=[baseline._run_free(q,None,'stock',key,mapping) for key in ALL_KEYS];ticks+=sum(x['ticks'] for x in original)
        reads=[];history_weight,history=prior_outputs(seed)
        for key,row,old in zip(ALL_KEYS,original,history,strict=True):
            r=score_read(q,key);ticks+=r['ticks'];assert free_sig(r)==free_sig(row),'score observer changed original stock path'
            qual=evaluate(r,baseline.target(key,mapping));r.update(qualification=qual,seen=key in baseline.A_TRAIN,
                historical_exact=(r['tokens'],r['finish'],r['ticks'])==(old['tokens'],old['finish_reason'],old['ticks']),signature=free_sig(r))
            reads.append(public_read(r))
        assert capture_native_checkpoint(q)==trained and fixture.weight_sha(q)==weight
        by_class={int(x):[] for x in mapping}
        for r in reads:by_class[r['qualification']['expected']].append(r['qualification']['qualified'])
        discriminative=all(any(v) for v in by_class.values()) and len({tuple(r['tokens']) for r in reads})>1
        return dict(seed=seed,status='complete',mapping=mapping,initial=before.state['runtime_sha256'],initial_weight=initial_weight,
                    historical_initial_weight_exact=initial_weight==history_weight,training=training,parent=trained.state['runtime_sha256'],weight=weight,
                    reads=reads,positive=[r['prompt'] for r in reads if r['qualification']['qualified']],
                    seen_positive=[r['prompt'] for r in reads if r['seen'] and r['qualification']['qualified']],
                    discriminative_probe=discriminative,physical_ticks=ticks)
    finally:q.close()


def role_selection(adapter,key):
    q,b=adapter.owner,adapter.bank;pin=b.fingerprint();before=capture_native_checkpoint(q)
    h=n2.source_code(q,b.layout,key);chem=q.chemistry
    energy=np.clip(n2._array(chem.zone_atp*(1-chem.zone_ado)),0.,1.);rec=[]
    for z in range(b.zones):
        v=getattr(q.moe_cortex,'_last_col_spikes',{}).get(z);rec.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
    c=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0.,1.)) for k in ('ach','ne','da','ht'))
    act=b.plan(h,energy,rec,c,b.zones,adaptive=False);reader=LocalReadingSession(b)
    rr=tuple(reader.read(h,act,active=(i,),threshold=.2,limit=2) for i in range(3))
    sel=select_native_roles(adapter,reader,rr,min_gap=.05,activation=act)
    report=dict(status=sel.status,margins=sel.margins,sources=sel.sources,activation_pin=rr[0].activation_pin,qualification_calls=sel.qualification_calls,
                ranks=[[dict(source=x.source,rank=x.rank) for x in r.hits] for r in rr],counts=[asdict(r.counts) for r in rr])
    assert b.fingerprint()==pin and capture_native_checkpoint(q)==before
    return sel,report


def literal_pair(adapter,key):
    """Predeclared exact teaching-source identity, independent of G05 inference."""
    if key not in baseline.A_TRAIN:return None,'not_seen_literal_source'
    b=adapter.bank;h=n2.source_code(adapter.owner,b.layout,key)
    matches=[p for p in b.pages if p.code.fingerprint==h.fingerprint]
    expected=f'actual-{baseline.A_TRAIN.index(key)}'
    if len(matches)!=1 or matches[0].key!=expected:return None,'literal_source_identity_not_unique'
    p=matches[0];others=[q for q in b.pages if q.key!=p.key and q.zone==p.zone and q.code.fingerprint!=h.fingerprint]
    if len(others)!=1:return None,'no_unique_same_zone_wrong_source'
    q=others[0];refs=(tuple(adapter.view.address(p.key,r) for r in ROLES),tuple(adapter.view.address(q.key,r) for r in ROLES))
    return tuple(prepare_native_read(adapter,rr,atlas_digest=sha256(f'n4-literal-{key}-{i}'.encode()).hexdigest()) for i,rr in enumerate(refs)),'qualified_literal'


def bridge_read(adapter,prepared,key,*,observe=False,targets=None):
    with open_native_read(adapter,prepared,mode='observe' if observe else 'C',budget=2,max_gain=.1) as receipt:
        with n2.capture_doses(adapter.owner,targets) as doses:out=score_read(adapter.owner,key)
    r=receipt[0];actual=[(w.position,e.tick,e.role.zone,e.role.role,e.role.key,e.role.lane_sha,e.dose) for w in r.windows for e in w.exposures]
    expected=[(*d['key'],d['record'],d['geometry'],d['applied']) for d in doses];assert actual==expected
    out.update(receipt=json.loads(r.wire()),doses=doses,effective_joins=r.count_effective_joins,operator_calls=r.operator_calls)
    return out


def caps(a,b):
    aa=n2._dose_map(a);bb=n2._dose_map(b)
    return {k:.8*min(aa[k]['cap'],bb[k]['cap']) for k in sorted(aa.keys()&bb.keys()) if min(aa[k]['cap'],bb[k]['cap'])>0}


def _public_physics(rows):
    return n2._public_rows(rows) if any(isinstance(v,np.ndarray) for row in rows for v in row.values()) else rows


def stock_parity(a,b):
    # Recorded branch/frame evidence was also independently compared exactly
    # in the first run; enforce it in the reproducible preflight as well.
    return (free_sig(a)==free_sig(b) and seal(a['scores'])==seal(b['scores'])
            and a['ca3_history']==b['ca3_history'] and a['queries']==b['queries']
            and all(seal(_public_physics(a[k]))==seal(_public_physics(b[k])) for k in ('columns','frames')))


def run_literal(core,bank,adapter,key,mapping,positives,prior):
    before=capture_native_checkpoint(core);weight=fixture.weight_sha(core);pin=bank.fingerprint();rng=n2._pin_rng()
    sel,g05=role_selection(adapter,key)
    prepared,status=literal_pair(adapter,key)
    if prepared is None:return dict(prompt=baseline.prompt(key),status=status,g05=g05,physical_ticks=0)
    stock=score_read(core,key);observe=bridge_read(adapter,prepared[0],key,observe=True)
    assert stock_parity(stock,observe) and stock_parity(stock,prior[baseline.prompt(key)])
    natural=[bridge_read(adapter,p,key) for p in prepared];targets=caps(natural[0]['doses'],natural[1]['doses'])
    arms={'stock':stock,'observe':observe,'natural_source':natural[0],'natural_wrong':natural[1]}
    # Old-positive stock probes immediately after the wrong-source intervention.
    after=[]
    for old in positives:
        r=score_read(core,old);r['qualification']=evaluate(r,baseline.target(old,mapping));r['same_prior']=stock_parity(r,prior[baseline.prompt(old)])
        after.append(r)
    if not targets:
        assert capture_native_checkpoint(core)==before and fixture.weight_sha(core)==weight and bank.fingerprint()==pin and n2._pin_rng()==rng
        return dict(prompt=baseline.prompt(key),status='no_common_positive_cap',g05=g05,
                    natural_arms={k:public_read(v) for k,v in arms.items()},old_after_natural_wrong=[public_read(r) for r in after],
                    physical_ticks=sum(x['ticks'] for x in [*arms.values(),*after]))
    matched=[bridge_read(adapter,p,key,targets=targets) for p in prepared];arms.update(source=matched[0],wrong=matched[1])
    old_after=[]
    for old in positives:
        r=score_read(core,old);r['qualification']=evaluate(r,baseline.target(old,mapping));r['same_prior']=stock_parity(r,prior[baseline.prompt(old)])
        old_after.append(r)
    a,b=matched;comp=n2.physical_compare(a,b);comp['dose_parity']=n2.dose_parity(a['doses'],b['doses'],targets)
    comp['qualified']=comp['dose_parity']['complete'] and all(comp[k] for k in ('same_input','same_ca3','same_ca3_history','same_ticks','same_presented_inputs'))
    for r in arms.values():r['qualification']=evaluate(r,baseline.target(key,mapping))
    assert capture_native_checkpoint(core)==before and fixture.weight_sha(core)==weight and bank.fingerprint()==pin and n2._pin_rng()==rng
    return dict(prompt=baseline.prompt(key),status='complete',g05=g05,literal_only=True,
                matched_compare=comp,targets=[dict(slot=k,dose=v) for k,v in targets.items()],arms={k:public_read(v) for k,v in arms.items()},
                old_after_natural_wrong=[public_read(r) for r in after],old_after_matched_wrong=[public_read(r) for r in old_after],
                physical_ticks=sum(x['ticks'] for x in [*arms.values(),*after,*old_after]))


def run_twin_owner(stock,root):
    seed=stock['seed'];mapping=mapping_for(seed)
    # Revalidate the original independently observed stock positives from their
    # actual full distribution and zone-event receipts (no pick by new output).
    recomputed=[r['prompt'] for r in stock['reads'] if evaluate(r,r['qualification']['expected'])['qualified']]
    if recomputed!=stock['positive']:raise ValueError('frozen stock qualification inconsistent')
    if not stock['seen_positive']:return dict(seed=seed,status='no_seen_stock_positive',physical_ticks=0)
    q=setup(seed,root);b=NativeKnowledgeCore(2,Layout(),capacity=len(baseline.A_TRAIN));view=CoordinateView(q,b)
    try:
        training=[];ticks=0
        for wave,ix,key in schedule(seed):
            h=n2.source_code(q,b.layout,key)
            with q.native_knowledge_session(b,h,mode='observe',budget=2) as session:
                row=baseline._train_lesson(q,None,'stock',key,mapping,wave,'A')
            doses=[d for w in session.windows for d in w['deliveries']]
            assert all(d['dose']==0 and d['base']==d['afferent'] for d in doses),'observe-only acquisition injected dose'
            old=next((x for x in b.pages if x.key==f'actual-{ix}'),None)
            status='already_acquired' if old else session.learn_observed(f'actual-{ix}') if row['updates'] else 'native_no_update'
            training.append(dict(wave=wave,source=key,signature=training_sig(row),updates=row['updates'],ticks=row['ticks'],status=status,observe_zero_rows=len(doses),source_sha=h.fingerprint))
            ticks+=row['ticks']
        trained=capture_native_checkpoint(q);weight=fixture.weight_sha(q)
        prior={};stock_by_prompt={r['prompt']:r for r in stock['reads']};training_exact=all(x['signature']==y['signature'] for x,y in zip(training,stock['training'],strict=True))
        for key in ALL_KEYS:
            r=score_read(q,key);r['qualification']=evaluate(r,baseline.target(key,mapping));r['same_stock']=stock_parity(r,stock_by_prompt[r['prompt']]);prior[r['prompt']]=r;ticks+=r['ticks']
        parity=all(r['same_stock'] for r in prior.values()) and training_exact and weight==stock['weight']
        pages=[dict(key=x.key,zone=x.zone,sha=x.fingerprint,event=x.event,source=x.code.fingerprint) for x in b.pages]
        observed_positives=[key for key in ALL_KEYS if baseline.prompt(key) in stock['positive'] and prior[baseline.prompt(key)]['qualification']['qualified']]
        assert capture_native_checkpoint(q)==trained
        result=dict(seed=seed,status='qualified_twin' if parity and observed_positives else 'observe_twin_parity_refused',
                    weight_exact=weight==stock['weight'],training_exact=training_exact,fresh_parent_exact=trained.state['runtime_sha256']==stock['parent'],
                    reads=[public_read(r) for r in prior.values()],training=training,pages=pages,positive=[baseline.prompt(k) for k in observed_positives])
        if not parity or not observed_positives or len(pages)!=2:
            if parity and len(pages)!=2:result['status']='source_acquisition_refused'
            result['physical_ticks']=ticks;return result
        adapter=NKB2GeometryPort(q,b,view);reads=[]
        # Audit all original observed and held source queries with strict G05;
        # never use any refusal to grant literal authority on a held query.
        result['g05_all']=[dict(prompt=baseline.prompt(key),**role_selection(adapter,key)[1]) for key in ALL_KEYS]
        if not any(literal_pair(adapter,key)[0] is not None for key in baseline.A_TRAIN if baseline.prompt(key) in stock['seen_positive']):
            result.update(status='no_qualified_positive_literal_pair',physical_ticks=ticks);return result
        for key in baseline.A_TRAIN:
            row=run_literal(q,b,adapter,key,mapping,observed_positives,prior);reads.append(row);ticks+=row['physical_ticks']
        result.update(status='complete' if any(r['status']=='complete' for r in reads) else 'literal_source_refused',literal_reads=reads,physical_ticks=ticks)
        return result
    finally:q.close()


def _root(td):
    root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}));(root/'merges.txt').write_text('#version: 0.2\n');return root


def run_stock():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=_root(td);rows=[run_stock_owner(s,root) for s in SEEDS]
    return dict(stage='stock',source=SOURCE,seeds=list(SEEDS),prior=audit_prior(),rows=rows,physical_ticks=sum(r['physical_ticks'] for r in rows))


def run_twin(stock):
    if stock['stage']!='stock' or stock['source']!=SOURCE or stock['seeds']!=list(SEEDS):raise ValueError('fixed stock baseline receipt required')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=_root(td);rows=[run_twin_owner(r,root) for r in stock['rows']]
    return dict(stage='twin',source=SOURCE,seeds=list(SEEDS),stock_pin=seal(stock),rows=rows,physical_ticks=sum(r['physical_ticks'] for r in rows))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('stock','twin'),required=True);p.add_argument('--stock',type=Path);a=p.parse_args()
    if a.stage=='stock':out=run_stock()
    else:
        if a.stock is None:p.error('--stock is required')
        out=run_twin(json.loads(a.stock.read_text()))
    print(json.dumps(out,allow_nan=False))
