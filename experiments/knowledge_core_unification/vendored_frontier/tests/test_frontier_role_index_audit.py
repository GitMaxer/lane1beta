import unittest,math
from dataclasses import asdict
from copy import deepcopy
from tools.probes.frontier_role_index_audit import (ARMS,PIN,FOCUS,KEYS,PAIRS,TRIPLETS,A_KEYS,STAGES,VKEYS,VPAIRS,VTRIPLETS,
    audit_receipt,audit,parse,cross,recalc_gate)
from tools.probes.frontier_geometry_contract import distance,summarize_distances,ordering,opposing_margin_bound


def receipt():
    blank=dict(applied=False,residual_norm=0.,base_cosine=1.,reason='single_pole');d=asdict(distance((1.,),(1.,)))
    return dict(poles=1,native_pole_indices=[0],question_count=0,question_available=True,
                early=[dict(blank)],late=dict(blank),early_applied=False,late_applied=False,
                early_pole_deltas=[dict(d)],late_query_delta=dict(d))


def synthetic(label):
    """Artificial receipt layout for the audit contract, NEVER native evidence."""
    keys,pairs,triplets,focus,seed=(KEYS,PAIRS,TRIPLETS,FOCUS,1885) if label=='primary' else (
        VKEYS,VPAIRS,VTRIPLETS,FOCUS+('held_role_question','held_near_identity'),1886)
    t=dict(zip(KEYS,(2042,2330,2042,2330,2042,2330,2330,2042,3,4,3,4,2042,2330,5,6)))
    t.update(dict(zip(VKEYS[6:],(2042,2330,2330,2042,2042,2330))))
    z={key:(float(i+1),1.) for i,key in enumerate(keys)}
    rows=[dict(stage='fixture_result',vocab=32,exact_restore=True,arms={a:receipt() for a in ARMS}),
        dict(stage='start',label=label,seed=seed,shape=[4,256],vocab=50257,arms=list(ARMS),gain=.25,pinned_main=PIN,
             min_relative_separation=.05,cases=len(keys),pair_count=len(pairs),matched_count=len(triplets),
             source=dict(source_checkout_tracked_dirty=False,source_checkout_sha='fake',runtime_source_sha256='same',diagnostic_source_sha256='same'))]
    ret={}
    for phase,arm in [('fresh','stock')]+[('post_A',a) for a in ARMS]:
        cases={}
        for k in A_KEYS:
            target=2042 if k.endswith('black') else 2330;ok=phase=='post_A';r=dict(stage='A_case',phase=phase,arm=arm,key=k,
                exact=ok,first_correct=ok,decision_ids=[target,50256] if ok else [1,2],eventless=0,physical_ticks=3,
                first_rank=dict(eventful=True,full_vocabulary_count=50257,rank=1 if ok else 10),intervention=receipt())
            rows.append(r);cases[k]=r
        ret[(phase,arm)]=cases;rows.append(dict(stage='A_panel',phase=phase,arm=arm,exact=8 if phase=='post_A' else 0,total=8,eventless=0,exact_restore=True))
    rows.extend(dict(stage='A_train',wave=i,pairs=12,ticks=120) for i in (1,2,3))
    rows.append(dict(stage='A_gate',total=8,exact=8,new_heldout=[k for k in A_KEYS if 'heldout' in k],qualified=True))
    panels={}
    for arm in ARMS:
        scope=label+'/'+arm;cs={};ps={};ds={}
        for k in keys:
            v=z[k];n=math.hypot(*v);event=k!='role.question';target=t[k];r=dict(stage='case',scope=scope,key=k,prompt='synthetic '+k,target_id=target,
                output='synthetic',eventful=event,eventless_decisions=0 if event else 1,physical_ticks=3,first_rank=dict(eventful=event,full_vocabulary_count=50257,rank=1 if event else None,nll=1. if event else None,margin=1. if event else None),
                frame_ticks=[2],first_physical_frames=[1,2],stage_norms={s:n if s!='decoder_read' or event else None for s in STAGES},
                decision_ids=[target,50256] if event else [],first_correct=event,exact_eos=event,intervention=receipt(),
                stock_delta=None if arm=='stock' else {s:asdict(distance(v,v) if s!='decoder_read' or event else distance(None,None)) for s in STAGES},selection_same_as_stock=None if arm=='stock' else True)
            cs[k]=r;rows.append(r)
        for k,kind,a,b in pairs:
            x,y=z[a],z[b];ev=cs[a]['eventful'] and cs[b]['eventful'];d={s:distance(x,y) if s!='decoder_read' or ev else distance(None,None) for s in STAGES};ds[k]=d
            q=dict(stage='pair',scope=scope,pair=k,kind=kind,left=a,right=b,events=[cs[a]['eventful'],cs[b]['eventful']],layers={k:asdict(v) for k,v in d.items()},route_dtw=dict(available=True,cost=0.),
                opposing_margin_bound=None if kind=='same' else opposing_margin_bound(x if ev else None,y,(1.,0.),(0.,1.)))
            ps[k]=q;rows.append(q)
        for k in (keys[0],keys[4]):rows.append(dict(stage='repeat',scope=scope,key=k,exact=True))
        p=dict(stage='panel',scope=scope,counts=dict(cases=len(keys),first_correct=len(keys)-1,exact_eos=len(keys)-1,eventful_first=len(keys)-1,active_early=0,active_late=0),
            exact_restore=True,full_vocab=50257,layers=summarize_distances(list(ps.values()),STAGES),
            matched_ordering={n:{s:ordering(ds[a][s],ds[b][s]) for s in STAGES} for n,a,b in triplets})
        rows.append(p);panels[arm]=(cs,ps,p)
    rows.append(dict(stage='baseline_reproduction',label=label,exact_prior_pair_collisions=False if label=='primary' else None,stock_collision_pairs=[]))
    gates={}
    for arm in ARMS[1:]:
        c,f,l=recalc_gate(panels['stock'],panels[arm],ret[('post_A',arm)],focus,True);gates[arm]=l
        rows.append(dict(stage='candidate_gate',arm=arm,controls=c,contrasts=f,local_gate=l,install_authorized=False))
    rows.append(dict(stage='summary',label=label,seed=seed,status='actual_native_role_index_complete',arms=5,cases=5*len(keys),pairs=5*len(pairs),repeats=10,A_controls=48,
        A_gate=True,local_gates=gates,prior_collisions_reproduced=False if label=='primary' else None,exact_restore=True,source_main=PIN,no_install=True,raw_vectors_published=False))
    return rows


class AuditContract(unittest.TestCase):
    def test_extract_markers(self):self.assertEqual(parse('time FRONTIER032 {"stage":"case"}\nFRONTIER032_GUARD peak 10\n'),[{'stage':'case'}])
    def test_complete_primary_and_validation(self):
        result=cross(audit(synthetic('primary'),'primary'),audit(synthetic('validation'),'validation'))
        self.assertEqual(result['status'],'complete_cross_seed_aggregate_audit');self.assertFalse(any(result['eligible_further_research'].values()))
    def test_dropped_case_refused(self):
        rows=synthetic('primary');rows.pop(next(i for i,r in enumerate(rows) if r['stage']=='case'))
        with self.assertRaises(ValueError):audit(rows,'primary')
    def test_forged_gate_refused(self):
        rows=synthetic('primary');next(r for r in rows if r['stage']=='candidate_gate')['local_gate']=True
        with self.assertRaises(ValueError):audit(rows,'primary')
    def test_inactive_changed_receipt_refused(self):
        r=receipt();r['late_query_delta']=asdict(distance((1.,0.),(0.,1.)))
        with self.assertRaises(ValueError):audit_receipt(r,'stock')
    def test_bound_violation_refused(self):
        r=receipt();r['late']['residual_norm']=.75
        with self.assertRaises(ValueError):audit_receipt(r,'joint')
    def test_cross_source_refused(self):
        p=audit(synthetic('primary'),'primary');v=audit(synthetic('validation'),'validation');v['source']['runtime_source_sha256']='unknown'
        with self.assertRaises(ValueError):cross(p,v)
    def test_changed_raw_prompt_refused(self):
        rows=synthetic('primary');r=next(r for r in rows if r['stage']=='case' and r['scope']=='primary/order');r['stock_delta']['raw_prompt']=asdict(distance((1.,),(2.,)))
        with self.assertRaises(ValueError):audit(rows,'primary')

if __name__=='__main__':unittest.main()
