#!/usr/bin/env python3
"""Archived actual apical provenance: no inferred row from altered cue.

Compare actual returned apical row against selected native telemetry only
when one positive native row and *exact same delivered query bytes* are
observed. Query changes and ambiguous joins kept separate; actual resolver
cache hits distinguished. No claim that differing rows are automatically
wrong for a legitimately transformed query.
"""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,unpack,req

def classify(z,selected=None):
    unpack(z['query']);res=z['resolvers'];row=z['pole_idx'];inds=z['native_selected_indices'];out=dict(status=z['status'],trace_status=z['trace_status'],actual_row=row,selected_indices=inds,fresh_resolver=bool(res),query_sha=z['query']['sha256'])
    if res:
        req(len(res)==1 and res[0]['row']==row and abs(res[0]['resonance']-z['resonance'])<1e-8,'actual apical resolver/returned receipt join');unpack(res[0]['query'])
    if len(inds)!=1 or inds[0]<0:out['row_relation']='no_single_positive_selected_row'
    elif row is None:out['row_relation']='apical_abstain'
    elif row==inds[0]:out['row_relation']='same_row'
    else:out['row_relation']='different_row_not_automatically_alias'
    if len(inds)!=1 or inds[0]<0:out['comparison']='no_single_positive_selected_row'
    elif selected is None:out['comparison']='no_exact_selected_query_witness'
    elif selected['sha256']!=z['query']['sha256']:out['comparison']='different_actual_query_bytes'
    elif row is None:out['comparison']='same_query_apical_abstain'
    elif row==inds[0]:out['comparison']='same_query_same_row'
    else:out['comparison']='same_query_different_row'
    return out

def run(path):
    d=collections.defaultdict(list);train=collections.defaultdict(list);done=set();restored=set()
    for r in iter_receipts(path):
        st=r['stage']
        if st=='arm_terminal'and r['status']=='COMPLETE':done.add((r['order'],r['mode']))
        elif st=='arm_restored':restored.add((r['order'],r['mode']))
        elif st=='panel'and 'actual_apical'in r:
            sel=[x for x in r['geometry']if x['stage']=='hmce_selected'];q=sel[0]['selected_query']if len(sel)==1 and len(sel[0]['poles'])==1 else None
            for z in r['actual_apical']:
                x=classify(z,q);x.update(source=r['key'],tick=z['tick']);d[(r.get('order'),r.get('arm'),r['tag'])].append(x)
        elif st=='train_query':train[(r['order'],r['arm'],r['wave'])].append(r)
        elif st=='hmce_apical_wave':
            candidates=train[(r['order'],r['arm'],r['wave'])]
            for z in r['actual_apical']:
                same=[x for x in candidates if len(x['poles'])==1 and x['q']['sha256']==z['query']['sha256'] and x['indices']==z['native_selected_indices']]
                q=same[0]['q']if same else None;x=classify(z,q);x.update(tick=z['tick'],matching_train_sources=sorted({y['key']for y in same}))
                d[(r['order'],r['arm'],'train')].append(x)
    complete=done&restored
    return dict(scope='actual passive apical resolver/return receipt; exact same delivered q comparison only',groups={'/'.join(str(v)for v in k):dict(n=len(rs),comparison=dict(collections.Counter(r['comparison']for r in rs)),trace_status=dict(collections.Counter(str(r['trace_status'])for r in rs)),fresh_resolver=sum(r['fresh_resolver']for r in rs),actual_apical_row_relation=dict(collections.Counter(r['row_relation']for r in rs)),same_query_different_row=[r for r in rs if r['comparison']=='same_query_different_row'])for k,rs in d.items()if k[:2]in complete})

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v['comparison']for k,v in d['groups'].items()})
if __name__=='__main__':main()
