import unittest
from dataclasses import asdict
from tools.probes.frontier_geometry_contract import distance
from tools.probes.frontier_geometry_audit import audit,audit_distance,parse

class GeometryAudit(unittest.TestCase):
    def test_extract_real_rows_only(self):
        self.assertEqual(parse('time FRONTIER031 {"stage":"case"}\nFRONTIER031_GUARD peak 12\n'),[{'stage':'case'}])
    def test_missing_refuses(self):
        with self.assertRaises(ValueError):audit([])
    def test_numeric_eventless_refuses(self):
        d=asdict(distance(None,(1.,)));d['l2']=0
        with self.assertRaises(ValueError):audit_distance(d,False)
    def test_valid_distance(self):audit_distance(asdict(distance((1.,2.),(2.,3.))),True)
    def test_wrong_relative_distance_refuses(self):
        d=asdict(distance((1.,),(2.,)));d['relative_l2']=0.
        with self.assertRaises(ValueError):audit_distance(d,True)
    def test_zero_cosine_refuses(self):
        d=asdict(distance((0.,),(1.,)));d['cosine_distance']=0.
        with self.assertRaises(ValueError):audit_distance(d,True)

# Pure synthetic aggregate structure only, never native evidence. It verifies
# completeness logic on a complete receipt layout and on dropped rows.
def synthetic_rows():
    from tools.probes.frontier_geometry_audit import SCOPES,STAGES,KEYS,PAIRS,TRIPLETS,A_KEYS
    from tools.probes.frontier_geometry_contract import summarize_distances,ordering,opposing_margin_bound
    import math
    target_labels=dict(zip(KEYS,(1,2,1,2,1,2,2,1,3,4,3,4,1,2,5,6)))
    rows=[dict(stage='fixture_result',vocab=32,exact_restore=True),
          dict(stage='start',vocab=50257,probe_cases=16,pair_count=11,source={})]
    vectors={key:(float(i+1),1.) for i,key in enumerate(KEYS)}
    for scope in SCOPES:
        cases=[];pairs=[];by={}
        for key in KEYS:
            t=target_labels[key];event=key!='neg.no';v=vectors[key];norm=math.hypot(*v)
            c=dict(stage='case',scope=scope,key=key,target_id=t,eventful=event,
                   first_rank=dict(eventful=event,full_vocabulary_count=50257,rank=1 if event else None,nll=1. if event else None,margin=1. if event else None),
                   stage_norms={s:norm if s!='decoder_read' or event else None for s in STAGES},
                   frame_ticks=[2],first_physical_frames=[1,2],zonal_event_ticks=[event],route_sums=[1.],active_zone_ids=[[0]],
                   decision_ids=[t,50256] if event else [],first_correct=event,exact_eos=event,eventless_decisions=0 if event else 1,
                   output='synthetic',physical_ticks=3)
            rows.append(c);cases.append(c);by[key]=c
        distances={}
        for key,kind,a,b in PAIRS:
            ev=by[a]['eventful'] and by[b]['eventful'];x,y=vectors[a],vectors[b]
            d={s:distance(x,y) if s!='decoder_read' or ev else distance(None,y) for s in STAGES}
            distances[key]=d
            q=dict(stage='pair',scope=scope,pair=key,kind=kind,left=a,right=b,events=[by[a]['eventful'],by[b]['eventful']],
                   layers={k:asdict(v) for k,v in d.items()},route_dtw=dict(available=True,cost=0.),
                   opposing_margin_bound=None if kind=='same' else opposing_margin_bound(x if ev else None,y,(1.,0.),(0.,1.)))
            rows.append(q);pairs.append(q)
        for k in ('lex.black','role.base'):rows.append(dict(stage='repeat',scope=scope,key=k,exact=True))
        rows.append(dict(stage='panel',scope=scope,exact_restore=True,full_vocab=50257,
                         counts=dict(exact_eos=15,first_correct=15,eventful_first=15),layer_summary=summarize_distances(pairs,STAGES),
                         matched_ordering={n:{s:ordering(distances[p][s],distances[q][s]) for s in STAGES} for n,p,q in TRIPLETS}))
    for state in ('fresh','post_A_presentations'):
        for k in A_KEYS:rows.append(dict(stage='acquisition_case',state=state,key=k,exact=state!='fresh'))
        for k in KEYS:
            ev=k!='neg.no';v=vectors[k]
            rows.append(dict(stage='mode_delta',state=state,key=k,same_origin=True,old_event=ev,new_event=ev,
                     layers={s:asdict(distance(v,v) if s!='decoder_read' or ev else distance(None,None)) for s in STAGES}))
    for mode in ('native','consistent'):
        for k in KEYS:
            ev=k!='neg.no';v=vectors[k]
            rows.append(dict(stage='state_delta',mode=mode,key=k,old_event=ev,new_event=ev,
                     layers={s:asdict(distance(v,v) if s!='decoder_read' or ev else distance(None,None)) for s in STAGES}))
    for w in (1,2,3):rows.append(dict(stage='A_train',wave=w,pairs=12,ticks=120))
    rows.append(dict(stage='A_gate',total=8,exact=8,new_heldout=[k for k in A_KEYS if 'heldout' in k],qualified=True))
    rows.append(dict(stage='summary',status='actual_native_geometry_complete',panels=4,case_runs=64,repeats=8,no_install=True))
    return rows

class CompleteStructure(unittest.TestCase):
    def test_complete_aggregate_structure(self):
        self.assertEqual(audit(synthetic_rows())['status'],'complete_aggregate_evidence_audit')
    def test_dropped_native_case_is_rejected(self):
        rows=synthetic_rows();idx=next(i for i,r in enumerate(rows) if r['stage']=='case');rows.pop(idx)
        with self.assertRaises(ValueError):audit(rows)
    def test_forged_panel_count_is_rejected(self):
        rows=synthetic_rows();next(r for r in rows if r['stage']=='panel')['counts']['exact_eos']=16
        with self.assertRaises(ValueError):audit(rows)

if __name__=='__main__':unittest.main()
