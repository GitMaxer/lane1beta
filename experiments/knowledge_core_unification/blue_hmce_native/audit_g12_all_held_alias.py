#!/usr/bin/env python3
"""Independent exact alias sweep across all G12c source categories.
No targets, outputs or model data; raw source IDs are distinct, observed q/row/read can alias.
"""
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
        if (a,t)not in(('stock_A','post-first'),('conflict_true','retention-first'),('conflict_true','post-second')):continue
        d=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];q=[x for x in r['events']if x['stage']=='selected_query'];req(len(d)==len(q)==1,'actual first onset and selected native query');unpack(d[0]['read']);unpack(q[0]['q']);p[t,r['key']]=(q[0]['q']['sha256'],tuple(q[0]['indices']),d[0]['read']['sha256'])
    req(len(p)==108,'three genuinely observed 36-source panels');out={}
    for facet in ('color','symbol'):
        f=lambda k:(p['post-first',k],p['retention-first',k])if facet=='color'else(p['post-second',k],)
        fit=[k for k,c in cases.items()if c['facet']==facet and c['split']=='train'];req(len(fit)==16,'fixed raw training source cohort');mp=collections.defaultdict(list)
        for k in fit:mp[f(k)].append(k)
        g={}
        for cat in ('known_paraphrase','new_partner','unknown_ref'):
            h=[k for k,c in cases.items()if c['facet']==facet and c['category']==cat];matches=[dict(held=k,exact_train_matches=mp.get(f(k),[]),native_fingerprints=f(k))for k in h];g[cat]=dict(n=len(h),unique_actual_states=len({f(k)for k in h}),exact_alias_train=sum(bool(x['exact_train_matches'])for x in matches),novel_unique_states=len({f(k)for k in h}-set(mp)),matches=matches)
        out[facet]=dict(train_source_count=len(fit),train_unique_native_states=len(mp),groups=g)
    return dict(scope='exact physical onset q/row/read fingerprints across all genuinely observed true-conflict held sources; no independent physical generalization',arms=out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({f:{'train_unique':x['train_unique_native_states'],'groups':{k:{z:v for z,v in y.items()if z!='matches'}for k,y in x['groups'].items()}}for f,x in d['arms'].items()})
