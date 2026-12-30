#!/usr/bin/env python3
"""Conservative native free event-availability localization from exact receipts.

No energy or causal neuromodulator inference; physical spike/Mesh/router and
native decoder-event evidence, compared per source on completed arms only.
"""
import argparse,collections,gzip,json
from pathlib import Path
import numpy as np
from audit_native_v2 import unpack,score,req

def measure_frame(f):
    z={}
    for key in ('input','weights','spikes','mesh','winner','final','router'):
        a=unpack(f[key])if f[key]is not None else None
        z[key+'_l1']=float(np.abs(a).sum())if a is not None else None
        z[key+'_l2']=float(np.linalg.norm(a))if a is not None else None
        z[key+'_nonzero']=int(np.count_nonzero(a))if a is not None else None
        if key in ('winner','final'):
            z[key+'_source_counts']={str(int(k)):int(n)for k,n in zip(*np.unique(a,return_counts=True))}if a is not None else {}
    return dict(tick=f['tick'],before=f['before'],active=f['active'],**z)

def panel(r):
    first=r['ranks'][0]if r['ranks']else None
    if first is None:return None
    score(first)
    receipts=[z for z in r['receipts']if z['position']==0];req(len(receipts)==1,'first read native receipt')
    receipt=receipts[0]
    prep=[measure_frame(f)for f in r['events']if f['stage']=='physical'and f['prep']]
    decode=[measure_frame(f)for f in r['events']if f['stage']=='physical'and not f['prep']and f['position']==0]
    req([q['tick']for q in decode]==receipt['physical_frame_ticks'],'actual first decoder recovery physical frames')
    selected=[f for f in r['events']if f['stage']=='selected_query'];req(len(selected)==1,'actual selected source query')
    comp=[f for f in r['events']if f['stage']=='decoder_component'and f['pos']==0]
    read=unpack(comp[0]['read'])if len(comp)==1 else None
    full=bool(first['eventful']);req(receipt['eventful']==full,'native eventfulness receipt agreement')
    return dict(key=r['key'],split=r['split'],eventful=full,status=receipt['status'],exact=r['exact'],winner=first.get('winner'),expected=r['expected'][0]if r['expected'] else None,actual_windows=len(receipt['windows']),first_ticks=len(decode),prep=prep,decode=decode,CA3_indices=selected[0]['indices'],CA3_resonances=selected[0]['resonances'],CA3_selected_sha=selected[0]['q']['sha256'],read_norm=float(np.linalg.norm(read))if read is not None else None,read_sha=comp[0]['read']['sha256']if comp else None)

def summarize(rows):
    out={}
    for status in ('all','eventful','eventless'):
        rs=[r for r in rows if status=='all'or r['eventful']==(status=='eventful')]
        frames=[x for r in rs for x in r['decode']]
        vals={}
        for field in ('input','spikes','mesh','winner','final','router'):
            fs=[x[field+'_l1']for x in frames if x[field+'_l1']is not None]
            vals[field]=dict(frames=len(fs),zero=sum(x==0 for x in fs),median_l1=float(np.median(fs))if fs else None)
        source_counts={}
        for field in ('winner','final'):
            cnt=collections.Counter()
            for x in frames:cnt.update(x[field+'_source_counts'])
            source_counts[field]=dict(cnt)
        out[status]=dict(n=len(rs),mesh_source_counts=source_counts,native_statuses=dict(collections.Counter(r['status']for r in rs)),median_first_ticks=float(np.median([r['first_ticks']for r in rs]))if rs else None,physical_frames=vals,all_decode_spikes_zero=sum(all(x['spikes_l1']==0 for x in r['decode'])for r in rs),any_decode_spikes=sum(any((x['spikes_l1']or 0)>0 for x in r['decode'])for r in rs),all_decode_mesh_zero=sum(all(x['mesh_l1']==0 for x in r['decode'])for r in rs),median_read_norm=float(np.median([r['read_norm']for r in rs if r['read_norm']is not None]))if any(r['read_norm']is not None for r in rs)else None)
    return out

def run(path):
    open0=gzip.open if str(path).endswith('.gz')else open
    d=collections.defaultdict(dict);completed=set();restored=set()
    with open0(path,'rt')as f:
        for l in f:
            r=json.loads(l)
            if r['stage']=='arm_terminal'and r['status']=='COMPLETE':completed.add((r['order'],r['mode']))
            elif r['stage']=='arm_restored':restored.add((r['order'],r['mode']))
            elif r['stage']=='panel'and r['tag']in('post-first','retention-first','post-second')and r['expected']:
                z=panel(r)
                if z is not None:d[(r['order'],r['mode'],r['tag'])][r['key']]=z
    exact=completed&restored
    d={k:v for k,v in d.items()if k[:2]in exact}
    compared={};stats={}
    for k,rs in d.items():
        stats['/'.join(k)]=summarize(list(rs.values()))
        if k[1]=='stock':continue
        stock=d.get((k[0],'stock',k[2]),{});both=[(stock[key],r)for key,r in rs.items()if key in stock]
        lost=[(a,b)for a,b in both if a['eventful']and not b['eventful']];gain=[(a,b)for a,b in both if not a['eventful']and b['eventful']]
        compared['/'.join(k)]=dict(pairs=len(both),eventful_both=sum(a['eventful']and b['eventful']for a,b in both),lost=[dict(key=a['key'],stock=a,candidate=b)for a,b in lost],gained=[dict(key=a['key'],stock=a,candidate=b)for a,b in gain],lost_native_statuses=dict(collections.Counter(b['status']for a,b in lost)),lost_candidate_summary=summarize([b for a,b in lost]))
    return dict(scope='actual native physical availability localization, no causal physiological parameter inference',complete_restored_arms=sorted(exact),summary=stats,paired_stock=compared)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,c in d['paired_stock'].items():print(k,'pairs',c['pairs'],'eventful lost',len(c['lost']),'gained',len(c['gained']),c['lost_native_statuses'],c['lost_candidate_summary']['all'])
if __name__=='__main__':main()
