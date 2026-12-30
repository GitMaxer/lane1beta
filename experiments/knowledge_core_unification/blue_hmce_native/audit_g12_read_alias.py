#!/usr/bin/env python3
"""Post-qualification independent physical alias audit; no candidate tuning."""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,req,unpack
from audit_g12_read_bridge import source_index


def run(path):
    p={};cases=None
    for r in iter_receipts(path):
        if r['stage']=='start':cases=source_index(r)
        if r['stage']!='panel':continue
        a,t=r.get('arm'),r['tag']
        if (a,t)not in(('stock_A','post-first'),('conflict_true','retention-first')):continue
        d=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];q=[x for x in r['events']if x['stage']=='selected_query'];req(len(d)==len(q)==1,'actual first onset and selected native query')
        unpack(d[0]['read']);unpack(q[0]['q']);p[a,r['key']]=(q[0]['q']['sha256'],tuple(q[0]['indices']),d[0]['read']['sha256'])
    fit=[k for k,c in cases.items()if c['facet']=='color'and c['split']=='train'and c['template']==0];cal=[k for k,c in cases.items()if c['facet']=='color'and c['split']=='train'and c['template']==1];held=[k for k,c in cases.items()if c['facet']=='color'and c['category']=='known_paraphrase'];req(len(fit)==len(cal)==len(held)==8,'exact separate raw source templates')
    pair=lambda k:(p['stock_A',k],p['conflict_true',k]);d=[]
    for k in held:
        f=[j for j in fit if pair(j)==pair(k)];c=[j for j in cal if pair(j)==pair(k)];req(not(set(f)&set(c)),'raw source disjoint by template')
        d.append(dict(held=k,fit_exact_both_time=f,CAL_exact_both_time=c,current_q_row_read=p['conflict_true',k],prior_q_row_read=p['stock_A',k],physically_novel=not bool(f or c)))
    return dict(scope='actual q/row/516D exact native physical read alias across disjoint raw templates, not a held independent geometry test',fit_sources=len(fit),fit_unique_actual_pairs=len({pair(k)for k in fit}),CAL_sources=len(cal),CAL_unique_actual_pairs=len({pair(k)for k in cal}),CAL_exact_fit=sum(pair(k)in{pair(j)for j in fit}for k in cal),held_sources=len(held),held_unique_actual_pairs=len({pair(k)for k in held}),held_exact_fit=sum(bool(x['fit_exact_both_time'])for x in d),held_exact_CAL=sum(bool(x['CAL_exact_both_time'])for x in d),held_exact_either=sum(not x['physically_novel']for x in d),held_physically_novel=sum(x['physically_novel']for x in d),matches=d)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k!='matches'})
