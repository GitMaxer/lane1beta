"""N5 fixed whole-record G16 selection after independent stock qualification.

Only actual seen teaching observations are eligible for the explicit single
record request. G05 is still strict and is separately audited on all prompts.
Full-page C is a natural stock control, not a dose-matched role transport.
"""
from dataclasses import asdict
import json,tempfile
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_integration.native_conjunctive import select_same_page
from experiments.knowledge_core_unification.goa_orange_reading.reading import LocalReadingSession
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

SOURCE='7c7f87b3c938d671e37343b067d40e09557f20cd'
N4_SOURCE='5328df2f93b3cc7caf5d1fc5008a4d2d74ba33b3'
THRESHOLD=.2
GAP=.05


def same_page_selection(adapter,key):
    owner,b=adapter.owner,adapter.bank;before=capture_native_checkpoint(owner);bank_pin=b.fingerprint()
    h=n4.n2.source_code(owner,b.layout,key);chem=owner.chemistry
    energy=np.clip(n4.n2._array(chem.zone_atp*(1-chem.zone_ado)),0.,1.);rec=[]
    for z in range(b.zones):
        v=getattr(owner.moe_cortex,'_last_col_spikes',{}).get(z);rec.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
    c=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0.,1.)) for k in ('ach','ne','da','ht'))
    act=b.plan(h,energy,rec,c,b.zones,adaptive=False);reader=LocalReadingSession(b)
    results=tuple(reader.read(h,act,active=(i,),threshold=THRESHOLD,limit=None)for i in range(3))
    sel=select_same_page(adapter,reader,results,activation=act,min_gap=GAP)
    stock,calls=b.recall(h,act,limit=2,threshold=THRESHOLD)
    report=dict(status=sel.status,common_sources=sel.common_sources,winner_rank=sel.winner_rank,margin=sel.margin,
        qualifications=sel.qualification_calls,execution_permitted=sel.execution_permitted,
        complete=[r.complete_threshold_set for r in results],counts=[asdict(r.counts) for r in results],
        ranks=[[dict(source=x.source,rank=x.rank)for x in r.hits]for r in results],
        stock_full_page=[dict(key=r.page.key,zone=r.page.zone,rank=r.score*r.weight,score=r.score,field_scores=r.fields,pair_scores=r.interactions) for r in stock],stock_pair_calls=calls,
        selected_pins=[asdict(p)for p in sel.prepared.role_pins]if sel.prepared else [])
    assert capture_native_checkpoint(owner)==before and b.fingerprint()==bank_pin
    return sel,report


def full_page_read(adapter,key):
    q,b=adapter.owner,adapter.bank;h=n4.n2.source_code(q,b.layout,key)
    with q.native_knowledge_session(b,h,mode='C',budget=2,max_gain=.1) as session:
        out=n4.score_read(q,key)
    out['stock_full_page_windows']=session.windows
    out['stock_full_page_operator_calls']=sum(w['operator_calls'] for w in session.windows)
    out['stock_full_page_dose_sum']=sum(d['dose'] for w in session.windows for d in w['deliveries'])
    return out


def compare(a,b):
    c=n4.n2.physical_compare(a,b);c['actual_scores_exact']=n4.seal(a['scores'])==n4.seal(b['scores']);return c


def matched_qualified(c):
    return c['dose_parity']['complete'] and all(c[k]for k in ('same_input','same_ca3','same_ca3_history','same_ticks','same_presented_inputs'))


def run_panel(adapter,key,mapping,positives,prior):
    q,b=adapter.owner,adapter.bank;before=capture_native_checkpoint(q);weight=n4.fixture.weight_sha(q);pin=b.fingerprint();rng=n4.n2._pin_rng()
    _,g05=n4.role_selection(adapter,key);sel,g16=same_page_selection(adapter,key)
    literal,why=n4.literal_pair(adapter,key)
    result=dict(prompt=n4.baseline.prompt(key),g05=g05,g16=g16,literal_status=why,physical_ticks=0)
    if sel.prepared is None or literal is None:return {**result,'status':'no_complete_qualified_pair'}
    # Literal identity is only an independent post-selection comparator.
    if sel.prepared.role_pins!=literal[0].role_pins or sel.prepared.source!=literal[0].source:
        return {**result,'status':'selected_source_mismatch'}
    stock=n4.score_read(q,key);obs=n4.bridge_read(adapter,sel.prepared,key,observe=True)
    assert n4.stock_parity(stock,obs) and n4.stock_parity(stock,prior[result['prompt']])
    natural_goa=n4.bridge_read(adapter,sel.prepared,key);natural_literal=n4.bridge_read(adapter,literal[0],key);natural_wrong=n4.bridge_read(adapter,literal[1],key)
    assert n4.stock_parity(natural_goa,natural_literal) and natural_goa['doses']==natural_literal['doses']
    full=full_page_read(adapter,key);targets=n4.caps(natural_goa['doses'],natural_wrong['doses'])
    arms=dict(stock=stock,observe=obs,natural_goa=natural_goa,natural_literal=natural_literal,natural_wrong=natural_wrong,stock_full_page=full)
    old=[]
    for oldkey in positives:
        r=n4.score_read(q,oldkey);r['qualification']=n4.evaluate(r,n4.baseline.target(oldkey,mapping));r['same_prior']=n4.stock_parity(r,prior[r['prompt']]);old.append(r)
    comparisons={'natural_literal':compare(natural_goa,natural_literal),'stock_full_page':compare(natural_goa,full)}
    old_matched=[]
    if targets:
        goa=n4.bridge_read(adapter,sel.prepared,key,targets=targets);lit=n4.bridge_read(adapter,literal[0],key,targets=targets);wrong=n4.bridge_read(adapter,literal[1],key,targets=targets)
        arms.update(goa=goa,literal=lit,wrong=wrong)
        for name,x in [('literal',lit),('wrong',wrong)]:
            c=compare(goa,x);c['dose_parity']=n4.n2.dose_parity(goa['doses'],x['doses'],targets);c['qualified']=matched_qualified(c);comparisons[name]=c
        assert n4.stock_parity(goa,lit) and goa['doses']==lit['doses']
        for oldkey in positives:
            r=n4.score_read(q,oldkey);r['qualification']=n4.evaluate(r,n4.baseline.target(oldkey,mapping));r['same_prior']=n4.stock_parity(r,prior[r['prompt']]);old_matched.append(r)
    for r in arms.values():r['qualification']=n4.evaluate(r,n4.baseline.target(key,mapping))
    assert capture_native_checkpoint(q)==before and n4.fixture.weight_sha(q)==weight and b.fingerprint()==pin and n4.n2._pin_rng()==rng
    return {**result,'status':'complete'if targets and comparisons['wrong']['qualified']else 'dose_match_refused',
        'same_literal_source':True,'comparisons':comparisons,'arms':{k:n4.public_read(v)for k,v in arms.items()},
        'targets':[dict(slot=k,dose=v)for k,v in targets.items()], 'old_after_natural_controls':[n4.public_read(r)for r in old],
        'old_after_matched_wrong':[n4.public_read(r)for r in old_matched], 'physical_ticks':sum(x['ticks']for x in [*arms.values(),*old,*old_matched])}


def run_twin_owner(stock,root):
    seed=stock['seed'];mapping=n4.mapping_for(seed)
    checked=[r['prompt']for r in stock['reads']if n4.evaluate(r,r['qualification']['expected'])['qualified']]
    if checked!=stock['positive']:raise ValueError('stock qualification changed')
    if not stock['seen_positive']:return dict(seed=seed,status='no_seen_stock_positive',physical_ticks=0)
    q=n4.setup(seed,root);b=NativeKnowledgeCore(2,Layout(),capacity=len(n4.baseline.A_TRAIN));view=CoordinateView(q,b)
    try:
        training=[];ticks=0
        for wave,ix,key in n4.schedule(seed):
            h=n4.n2.source_code(q,b.layout,key)
            with q.native_knowledge_session(b,h,mode='observe',budget=2)as s:
                row=n4.baseline._train_lesson(q,None,'stock',key,mapping,wave,'A')
            doses=[d for w in s.windows for d in w['deliveries']]
            assert all(d['dose']==0 and d['base']==d['afferent']for d in doses)
            old=next((x for x in b.pages if x.key==f'actual-{ix}'),None)
            status='already_acquired'if old else s.learn_observed(f'actual-{ix}')if row['updates']else 'native_no_update'
            training.append(dict(wave=wave,source=key,signature=n4.training_sig(row),updates=row['updates'],ticks=row['ticks'],status=status,observe_zero_rows=len(doses),source_sha=h.fingerprint));ticks+=row['ticks']
        trained=capture_native_checkpoint(q);weight=n4.fixture.weight_sha(q);prior={};stock_by_prompt={r['prompt']:r for r in stock['reads']}
        training_exact=all(x['signature']==y['signature']for x,y in zip(training,stock['training'],strict=True))
        for key in n4.ALL_KEYS:
            r=n4.score_read(q,key);r['qualification']=n4.evaluate(r,n4.baseline.target(key,mapping));r['same_stock']=n4.stock_parity(r,stock_by_prompt[r['prompt']]);prior[r['prompt']]=r;ticks+=r['ticks']
        parity=training_exact and weight==stock['weight'] and all(r['same_stock']for r in prior.values())
        pages=[dict(key=x.key,zone=x.zone,sha=x.fingerprint,event=x.event,source=x.code.fingerprint)for x in b.pages]
        observed_positives=[key for key in n4.ALL_KEYS if n4.baseline.prompt(key)in checked and prior[n4.baseline.prompt(key)]['qualification']['qualified']]
        result=dict(seed=seed,training_exact=training_exact,weight_exact=weight==stock['weight'],fresh_parent_exact=trained.state['runtime_sha256']==stock['parent'],reads=[n4.public_read(r)for r in prior.values()],training=training,pages=pages,positive=[n4.baseline.prompt(k)for k in observed_positives])
        assert capture_native_checkpoint(q)==trained
        if not parity or not observed_positives or len(pages)!=2:return {**result,'status':'twin_or_acquisition_refused','physical_ticks':ticks}
        adapter=NKB2GeometryPort(q,b,view)
        result['g05_all']=[dict(prompt=n4.baseline.prompt(k),**n4.role_selection(adapter,k)[1])for k in n4.ALL_KEYS]
        # Whole-record scope deliberately supplied for seen observations only.
        # Held queries are not silently reclassified as one-record requests.
        seen=[run_panel(adapter,k,mapping,observed_positives,prior)for k in n4.baseline.A_TRAIN]
        result.update(status='complete'if any(r['status']=='complete'for r in seen)else 'conjunctive_pair_refused',panels=seen,physical_ticks=ticks+sum(r['physical_ticks']for r in seen))
        return result
    finally:q.close()


def main(stage,stock=None):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:
        root=n4._root(td)
        if stage=='stock':rows=[n4.run_stock_owner(s,root)for s in n4.SEEDS]
        else:
            assert stock['stage']=='stock' and stock['source']==SOURCE and stock['seeds']==list(n4.SEEDS)
            rows=[run_twin_owner(r,root)for r in stock['rows']]
    return dict(stage=stage,source=SOURCE,n4_source=N4_SOURCE,seeds=list(n4.SEEDS),stock_pin=n4.seal(stock)if stock else None,rows=rows,physical_ticks=sum(r['physical_ticks']for r in rows))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('stock','twin'),required=True);p.add_argument('--stock',type=Path);a=p.parse_args()
    print(json.dumps(main(a.stage,json.loads(a.stock.read_text())if a.stock else None),allow_nan=False))
