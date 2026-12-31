"""Exact archive gateway lifecycle on three already independently audited native owners."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,record
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y268.audit import decode
from ..y276.bank import canonical,digest
from ..y287.receipts import paired
from .gateway import PhysicalArchive

def refused(fn):
    try:fn()
    except ValueError:return 1
    raise AssertionError('unsafe request accepted')

def run(d):
    _,checks=paired(d);c=d['capture'];seed=c['seed'];w=world(seed+20000,36);body=w.body
    m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    arc=PhysicalArchive(m,c['owner_pin'],c['encoder']['sha256'],c['recurrent']);groups={}
    for r in c['rows']:groups.setdefault(r['source'],[]).append(r)
    req=[];expected=[];source_req={};bad=0;archive_bytes=0
    for s,rows in groups.items():
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key)
        records=[]
        for r in rows:
            assert canonical(pins)==canonical(r['pins'])
            a=decode(r['raw']);src=np.array([v['source_map'] for v in r['physiology']],dtype='i1');h=np.array([.5 if v['chemistry'] is None else float(v['chemistry']['global_state'].get('ach',.5)) for v in r['physiology']],dtype='<f8')
            meta=dict(owner=c['owner_pin'],source=s,encoder=c['encoder']['sha256'],graph=c['recurrent_pin'],pins=r['pins'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r['sign'],raw=r['raw']['sha256'])
            physical=digest(canonical([meta,r['ids'],r['raw']['sha256'],r['physiology']]))
            records.append((meta,a,src,h,physical))
        rid=arc.admit(key,0,p,pins,records,expected_root=arc.root);source_req[key]=[]
        for i,(_,a,src,h,_) in zip(rid,records,strict=True):
            for j in range(len(h)):
                q=(key,i,j);req.append(q);source_req[key].append(q);expected.append((a[j],src[j],h[j]))
    archive_bytes=sum(len(v['blob']) for e in arc._entries.values() for v in e['records'].values())
    plan=arc.issue();out=arc.read(req,plan)
    def verify(out,expected):
        counts=dict(zonal_observation=0,recurrent_only=0,raw_silence=0)
        for v,(a,s,h) in zip(out,expected,strict=True):
            np.testing.assert_array_equal(v.raw.view('<u4'),a.view('<u4'));np.testing.assert_array_equal(v.source_map,s);np.testing.assert_array_equal(np.float64(v.ach).view('<u8'),np.float64(h).view('<u8'))
            assert not v.new_fact_authority and not v.raw.flags.writeable and not v.source_map.flags.writeable
            expected_kind='zonal_observation' if np.any(s>=0) else ('recurrent_only' if np.any(a!=0) else 'raw_silence')
            assert v.kind==expected_kind;counts[v.kind]+=1
        return counts
    counts=verify(out,expected);assert len(req)==c['physical_ticks']
    # Incorrect tick, wrong root plan and blob corruption: entire request rejected.
    k,rid,t=req[0];bad+=refused(lambda:arc.read([req[-1],(k,rid,999)],plan))
    foreign=PhysicalArchive(m,c['owner_pin'],c['encoder']['sha256'],c['recurrent']).issue();bad+=refused(lambda:arc.read([req[0]],foreign))
    entry=arc._entries[k]['records'][rid];oldblob=entry['blob'];entry['blob']=oldblob[:-1]
    try:bad+=refused(lambda:arc.read([req[-1],req[0]],plan))
    finally:entry['blob']=oldblob
    # Newly observed source in separate context, no original address changed.
    r0=arc.root;other=(HOME[0],HOME[1]+'-unrelated',HOME[2]);record(body,'unrelated-source',k[5],w.states[k[5]],place=other)
    m=m.refresh();ref=arc.refresh(m);assert ref['revoked']==0 and arc.root==r0
    bad+=refused(lambda:arc.read([req[0]],plan));plan2=arc.issue();verify(arc.read(req,plan2),expected)
    # Withdraw one captured actual witness, not unrelated source.
    body.revoke(w.receipts[k[5]][0]);m=m.refresh();ref2=arc.refresh(m);assert ref2['revoked']==1
    bad+=refused(lambda:arc.read([req[-1]],plan2));plan3=arc.issue()
    bad+=refused(lambda:arc.read([req[-1],req[0]],plan3));keep=[i for i,q in enumerate(req) if q[0]!=k];verify(arc.read([req[i] for i in keep],plan3),[expected[i] for i in keep])
    return dict(seed=seed,scope='historical physical archive and HKB lifecycle; no factual authority or runtime learning',actual_ticks=c['physical_ticks'],additional_ticks=0,records=sum(map(len,groups.values())),admitted_sources=len(groups),archive_bytes=archive_bytes,raw_coords=len(req)*128,source_map_coords=len(req)*128,ach_coords=len(req),event_counts=counts,invalid_atomic_reads=bad,unrelated_preserved_ticks=len(req),withdrawal_preserved_ticks=len(keep),unrelated_recheck=ref['rechecked'],withdrawal_recheck=ref2['rechecked'],withdrawn_source=k[5],qualified=bad==6)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
