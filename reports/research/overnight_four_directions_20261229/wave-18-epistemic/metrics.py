"""Small-panel diagnostic calibration. Source licensing is not world-truth correctness."""
import math,statistics
from collections import Counter
from receipt import classify

def auc(positive,negative):
    p=[float(x) for x in positive if x is not None and math.isfinite(float(x))];n=[float(x) for x in negative if x is not None and math.isfinite(float(x))]
    return None if not p or not n else sum((a>b)+.5*(a==b) for a in p for b in n)/(len(p)*len(n))

def strict_threshold(negative):
    """Strict > maximum calibration negative. No holdout labels used."""
    vals=[float(x) for x in negative if x is not None and math.isfinite(float(x))]
    return max(vals) if vals else None

def rates(rows,t,field):
    if t is None:return None
    a=[r for r in rows if r['known']];b=[r for r in rows if not r['known']]
    def valid(r):return r['features'].get(field) is not None and r['features'][field]>t
    return dict(known_accepted=sum(map(valid,a)),known_total=len(a),negative_accepted=sum(map(valid,b)),negative_total=len(b))

def feats(q):
    e=q['epistemic'];d=q['distributions'][0];source=[x for x in q['events'] if x['phase']=='source'];assert source
    s=source[-1];final_son=[x for x in q['son_calls'] if x.get('phase','decoder')=='decoder'];son=final_son[0] if final_son else {};ground=(e.get('generation_verification') or {}).get('semantic_grounding',{})
    return dict(ca3_resonance=e.get('ca3_top1_resonance'),ca3_confidence=1.-float(e['epistemic_uncertainty']) if e.get('epistemic_uncertainty') is not None else None,meta_source_confidence=s['confidence'],meta_source_epistemic_confidence=1.-float(s['meta_epistemic']) if s['meta_epistemic'] is not None else None,
                decoder_p1=d['p1'],decoder_margin=d['margin'],decoder_confidence=1.-d['native_conflict'],son_confidence=son.get('confidence'),son_epistemic_confidence=(1.-son['meta_epistemic']) if 'meta_epistemic' in son else None,grounding_score=ground.get('semantic_closure_score'),grounded=(float(bool(ground.get('grounded'))) if ground else None))

def calibrate(a,b):
    """Fit each scalar strict threshold solely on a; report a/b source scope labels."""
    out={}
    for key in a[0]['features']:
        t=strict_threshold([q['features'][key] for q in a if not q['known']]);out[key]=dict(threshold=t,cal=rates(a,t,key),heldout=rates(b,t,key),cal_auc=auc([q['features'][key] for q in a if q['known']],[q['features'][key] for q in a if not q['known']]),heldout_auc=auc([q['features'][key] for q in b if q['known']],[q['features'][key] for q in b if not q['known']]))
    return out

def panel(r):
    counts=Counter(x['source'] for x in r['owners']);counts.update(('emit direction ' if r['seed']==180 else 'emit ordered literal ')+x['word'] for x in r['base']['cases'])
    rows=[]
    for q in r['queries']:
        z=classify(q,counts);f=feats(q);source=[x for x in q['calls'] if x['phase']=='source' and x['top_k']==5];t=source[0]['tick'] if len(source)==1 else None
        rows.append(dict(seed=r['seed'],i=q['i'],kind=q['kind'],context_kind=q['context_kind'],arm=q['arm'],chemical=q['chemical'],son_mode=q['son_mode'],extra_windows=q['extra_windows'],actual=q['decoder'],actual_complete=q['byte_complete'],known=q['kind']=='known',receipt=z,features=f,source_tick=t,onset=q['onset'],first_motor_tick=q['distributions'][0]['before'],source_available_before_motor=t is not None and t<=q['distributions'][0]['before']))
    return rows

def compact_arm(qs):
    kn=[q for q in qs if q['kind']=='known'];ng=[q for q in qs if q['kind']=='negative'];lex=[q for q in qs if q['kind']=='lexical']
    return dict(known_complete=sum(x['byte_complete'] for x in kn),known_total=len(kn),negative_nonempty=sum(bool(x['decoder'] and x['decoder'][0]!=50256) for x in ng),negative_eos=sum(x['observed_eos'] for x in ng),negative_total=len(ng),lexical_complete=sum(x['byte_complete'] for x in lex),lexical_total=len(lex),known_source_match=sum(x['lease_owner']==x['expected_owner'] for x in kn if x['arm']=='position_lease'),negative_positive_memory_rows=sum(bool(e['votes']) for x in ng for d in x['distributions'] for e in d['evidence']),son_calls=sum(len(q['son_calls']) for q in qs),son_alerts=sum(z['alert'] for q in qs for z in q['son_calls']),clarifications=sum(bool(q['epistemic']['active_inference_clarification_triggered']) for q in qs),eventless_count=sum(q['epistemic']['generation_finish_reason']=='no_mesh_event' for q in qs))
