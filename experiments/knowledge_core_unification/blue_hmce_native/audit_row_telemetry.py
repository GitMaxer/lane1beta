#!/usr/bin/env python3
"""Archived exact-byte join from actual CA3 cleanup-selected pole to Flat telemetry.

Single-pole selected output and unique matching positive cleanup row only.
Multiple matching rows, fallback, no cleanup, or multi-pole are explicitly
unqualified. Cannot infer a separate apical lookup; no apical hook in this
archive. No native mutation or new run.
"""
import argparse,collections,gzip,json
from pathlib import Path
from audit_native_v2 import unpack,req

def inspect(events):
    cl=[x for x in events if x['stage']=='ca3_cleanup']
    se=[x for x in events if x['stage']=='selected_query']
    if len(se)!=1:return dict(status='missing_selected')
    s=se[0]
    if len(s['poles'])!=1:return dict(status='multi_pole')
    p=s['poles'][0];unpack(p);unpack(s['q'])
    if p['sha256']!=s['q']['sha256']:return dict(status='selected_query_not_pole')
    match=[]
    for c in cl:
        unpack(c['pole'])
        if c['pole']['sha256']==p['sha256']and c['top_index']>=0 and not c['no_match']:
            match.append(c['top_index'])
    if not match:return dict(status='fallback_or_no_positive_cleanup',indices=s['indices'],cleanup_rows=[x['top_index']for x in cl])
    if len(set(match))!=1:return dict(status='ambiguous_identical_cleanup_pole',indices=s['indices'],cleanup_rows=match)
    if len(s['indices'])!=1:return dict(status='bad_flat_telemetry_cardinality',indices=s['indices'],cleanup_rows=match)
    return dict(status='MATCH'if s['indices'][0]==match[0]else'MISMATCH',cleanup_row=match[0],flat_row=s['indices'][0],matching_cleanup_calls=len(match),selected_sha=p['sha256'],resonances=s['resonances'])

def run(path):
    d=collections.defaultdict(list);finished=set();restored=set()
    op=gzip.open if str(path).endswith('.gz')else open
    with op(path,'rt')as f:
        for l in f:
            r=json.loads(l)
            if r['stage']=='arm_terminal'and r['status']=='COMPLETE':finished.add((r['order'],r['mode']))
            elif r['stage']=='arm_restored':restored.add((r['order'],r['mode']))
            elif r['stage']=='panel'and 'arm'in r:
                x=inspect(r['events']);x.update(source=r['key'],split=r['split'],eventful=r['ranks'][0]['eventful']if r['ranks']else None);d[(r['order'],r['arm'],r['tag'])].append(x)
            elif r['stage']=='train_query':
                # The pinned training observer receives ordinary prepare result
                # directly (the nested cap starts after raw-query entry), not
                # a separate selected_query event. Use its actual native
                # returned q/poles/indices/resonances, never infer a row.
                events=list(r['events'])
                if not any(z['stage']=='selected_query'for z in events):events.append(dict(stage='selected_query',q=r['q'],poles=r['poles'],indices=r['indices'],resonances=r['resonances']))
                x=inspect(events);x.update(source=r['key'],lesson=r['lesson'],wave=r['wave']);d[(r['order'],r['arm'],'train')].append(x)
    final=finished&restored
    return dict(scope='archived actual native CA3 cleanup to Flat selected telemetry only; separate apical resolver not observed, cannot infer apical mismatch',completed_arms=sorted(final),groups={'/'.join(k):dict(n=len(v),statuses=dict(collections.Counter(x['status']for x in v)),mismatches=[x for x in v if x['status']=='MISMATCH'],ambiguous=[x for x in v if x['status'] in ('ambiguous_identical_cleanup_pole','bad_flat_telemetry_cardinality')])for k,v in d.items()if k[:2]in final})

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v['statuses']for k,v in d['groups'].items()})
if __name__=='__main__':main()
