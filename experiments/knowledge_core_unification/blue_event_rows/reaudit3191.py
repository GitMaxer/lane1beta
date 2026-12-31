"""Read-only full audit of the frozen, completed Blue3191 native raw logs.

This never starts an organism. The expected JSONL digests were recorded at
terminal capture before the parser repair. No changed archive can be admitted
by recomputing a new self-hash. The compact result keeps the scientific gate.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from audit import audit
from chronology import compare

PINS={
    'scope_only':'1612b27114e79ae53455209cf1254b77e0fc33b10e2c02d89c4a8f8722fcd99d',
    'event_geometry':'3c84c851c5c41c904eb73ad2d253251b553c84f86f1fdfd4727b7ccfd21774e9',
    'assignment_swap':'0d317d64612a054b9ba80ed7bd6834621d2d07d1be915b0a7e2494c1cfb87882',
}
ANCHOR='01544de9071d505591eb6ebbdb9907fcaad7f8e095c77f30b26aeb67278ad489'
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def raw_held_join(path):
    """Independent read of only actual held panels, not the audit summaries."""
    with path.open() as f:
        start=json.loads(next(f));cases={c['key']:c for c in start['cases']};out={};score_n=eventful_score_n=0
        for line in f:
            r=json.loads(line)
            if r['stage']!='panel':continue
            score_n+=len(r['ranks']);eventful_score_n+=sum(x['eventful'] for x in r['ranks'])
            c=cases[r['key']]
            if r['tag']!='post-A' or c['split']!='heldout':continue
            key=r['key'];need(key not in out,'duplicate held raw source')
            first=r['ranks'][0];a=r['actual'];w=c['response_ids'][0]
            authority=[x['row'] for x in r['scoped'] if x['stage']=='scoped_selected_row' and x['authority']]
            trace=[x for x in r['scoped'] if x['stage']=='scoped_apical' and x['row'] is not None]
            out[key]=dict(expected=c['response'],observed=a['observed_output'],onset=first['eventful'],
                authority=bool(authority),authorized_rows=authority,
                unique_trace=bool(trace) and all(x['trace_status']=='unique' for x in trace),
                first_correct=bool(first['eventful'] and first['winner']==w),
                first_id=first.get('winner'),first_rank=first.get('rank'),EOS=a['learned_eos'],
                exact=(a['decision_ids']==[w,50256] and a['learned_eos'] and a['eventless_decisions']==0 and a['observed_output'].strip()==c['response']),
                decisions=a['decision_ids'],score_sha256=first['score_f32_sha256'])
    need(len(out)==16,'complete raw held source inventory')
    return out,score_n,eventful_score_n,start['source']

def run(directory):
    audits={};chronologies={};held={};summary={}
    for mode,digest in PINS.items():
        path=directory/(mode+'.jsonl')
        a=audit(path,mode,3191,expected_raw_sha=digest)
        need(a['status']=='COMPLETE' and a['anchor']==ANCHOR,'exact completed archived owner')
        audits[mode]=a;chronologies[mode]=a['geometry_chronology']
        hr,n,en,source=raw_held_join(path);held[mode]=hr
        # Run start emits runtime identity (dict for the current runner, legacy
        # source string permitted by other generic audits). It must match pin.
        need(source==RUNTIME,'exact runtime source pin')
        for k,r in hr.items():
            q=a['results']['heldout']['cases'][k]
            need((r['expected'],r['observed'],r['onset'],r['authority'],r['unique_trace'],r['first_correct'],r['first_id'],r['first_rank'],r['EOS'],r['exact'],r['decisions'],r['score_sha256'])==
                 (q['expected_output'],q['observed_output'],q['first_eventful'],q['authority'],q['unique_trace'],q['first_correct'],q['first_winner'],q['first_rank'],q['learned_eos'],q['exact'],q['decisions'],q['score']),
                 'independent held join differs from full score audit')
        summary[mode]={k:a[k] for k in ('status','anchor','raw_sha256','train_ticks','teacher_positions','scored_updates','eval_ticks','free')}
        summary[mode].update(chronology=chronologies[mode],full_score_vectors_checked=n,eventful_score_vectors_checked=en,
            results={s:{k:v for k,v in a['results'][s].items() if k!='cases'} for s in ('train','heldout')},
            negative={k:{'authority':v['authority'],'unique_trace':v['unique_trace'],'decisions':v['decisions']} for k,v in a['negative'].items()})
    gate=compare(audits,chronologies)
    modes=tuple(PINS);keys=set(held[modes[0]]);need(all(set(h)==keys for h in held.values()),'paired exact keys')
    pairs={}
    for key in sorted(keys):
        p=key.replace('-north-','-place-').replace('-south-','-place-')
        pairs.setdefault(p,[]).append(key)
    need(len(pairs)==8 and all(len(v)==2 for v in pairs.values()),'eight exact opposite-location pairs')
    common=sorted(k for k in keys if held['scope_only'][k]['onset'] and held['event_geometry'][k]['onset'])
    absent=sorted(k for k in keys if not held['scope_only'][k]['onset'])
    ca=sorted(k for k in keys if held['assignment_swap'][k]['authority'] and held['event_geometry'][k]['authority'])
    def errors(ks):return {m:sum(held[m][k]['exact'] for k in ks) for m in modes}
    return dict(status=gate['status'],scope='read-only archived seed3191 exact source/hash re-audit, no new compute or causal activation',
        runtime=RUNTIME,raw_pins=PINS,gate=gate,arms=summary,held_pairs=pairs,held=held,
        descriptive_strata={'common_eventful':{'keys':common,'exact_by_arm':errors(common)},
                            'scope_eventless':{'keys':absent,'exact_by_arm':errors(absent)},
                            'swap_geometry_common_authorized':ca,
                            'caveat':'onset and authority are post-treatment intermediates; this is descriptive, not isolated causal effect'},
        execution_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=run(a.directory);a.out.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(r['gate'],sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
