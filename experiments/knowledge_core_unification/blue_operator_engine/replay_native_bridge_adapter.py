"""Detached replay of actual archived stable/changing native bridge receipts.
No physical execution. Reconstruct exact frozen FIT reader/source frames via
VSA source encoding only; compare strongest uncached reader and archived
numeric resonance/bridge hash on actual archived positional clock receipts.
"""
from __future__ import annotations
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .native_bridge_adapter import NativePreparedBridgeAdapter
from .native_query_session import base,Geometry,corpus_plan,OperatorKernel,build_reader,KnowledgeFrame,sha,req
from .query_session import PreparedModelHandle
from .benchmark_query_session import normalized_bridge

SEEDS=(13843,13853)

def read(p):return json.loads(lzma.decompress(Path(p).read_bytes()))
def filehash(p):return sha256(Path(p).read_bytes()).hexdigest()

def replay(seed,assets,folder):
    folder=Path(folder);stable=folder/f'native_query_session_evidence_{seed}.json.xz';changing=folder/f'native_query_changing_mask_evidence_{seed}.json.xz'
    old=read(stable);new=read(changing)
    req(old['status']==new['status']=='complete' and old['rollback_exact']and new['rollback_exact'] and new['restored_prior_exact'],'qualified archived receipts')
    req(old['learned_pin']==new['learned_pin'] and old['model_generation_digest']==new['model_generation_digest'] and old['page_weight_hashes']==new['page_weight_hashes'],'same archived model/source owner')
    core=base.make_core(seed,assets);clock=int(core.chemistry.tick)
    try:
        rows,prov,words,*_=corpus_plan(core,seed,compact=True)
        req(json.loads(json.dumps(prov))==old['source']and list(words)==old['words'],'exact archived source encoding')
        geo=Geometry(seed+12150);fb={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows}
        frames={base.prompt(r,k):fb[tuple(r['key'])]for r in rows for k in (0,1)}
        reader=build_reader(OperatorKernel(geo,seed+278),'A','hybrid',rows,fb)
        req(int(core.chemistry.tick)==clock,'source reconstruction advanced physical clock')
    finally:core.close()
    model=PreparedModelHandle(reader.prepared,serial=1)
    req(model.generation.content_digest==old['model_generation_digest']and [sha(x.memory)for x in reader.prepared._pages]==old['page_weight_hashes'],'exact archived FIT reader generation and memory')
    adapter=NativePreparedBridgeAdapter(model,enabled=True,payload_cap=96);owner=object();out=[]
    for tag,p in [('stable',old),('changing',new)]:
        for case in p['cases']:
            a=case['arms']['cache'];obs=a['observations'];rr=[r for r in a['logs']if r['kind']=='post_read'];events=a['lifecycle']['cache_events']
            req(len(obs)==len(rr)>0,'actual native distribution/bridge routing records')
            frame=frames[case['prompt']];kframe=KnowledgeFrame(frame.h);req(all(r['frame']==frame.digest for r in rr),'actual archived immutable C frame pin')
            pin=dict(owner=owner,physical_epoch=object(),onset=object(),query=case['prompt'],frame=kframe,generation=model.generation)
            before=adapter.stats();adapter.begin_query(**pin,tick=obs[0]['clock_before']);ei=0;distributions=[]
            for o,r in zip(obs,rr):
                pos=o['pos'];tick=o['clock_before'];req(r['pos']==pos and len(o['frames'])==o['clock_after']-tick,'archived contiguous distribution receipt')
                frame_ticks=[f['tick']for f in o['frames']]
                req(adapter.begin_distribution(**pin,position=pos,tick=tick),'qualified replay distribution begin')
                idx=np.asarray(r['pages'],dtype=np.int64);g=np.asarray(r['g'],dtype=float);norm,total=normalized_bridge(r,reader)
                accesses=[]
                cb=adapter.callback(**{k:v for k,v in pin.items()if k!='frame'},position=pos,tick=tick,observe=accesses.append)
                x=reader.read_selected(frame,idx,g,bridge_read=cb);y=reader.read_selected(frame,idx,g)
                req(x[0].tobytes()==y[0].tobytes()==np.asarray(r['resonance'],dtype=np.float64).tobytes(),'actual archived full resonance and exact uncached bytes')
                expected=norm is not None
                req(len(accesses)==int(expected),'known branch callback presence')
                entry=dict(pos=pos,clock_before=tick,clock_after=o['clock_after'],actual_frame_ticks=frame_ticks,mask=idx.tolist(),g=g.tolist(),source_digest=frame.digest,
                    full_resonance_sha=sha(x[0]),exact_uncached=True,exact_archived=True,bridge_expected=expected)
                if expected:
                    e=events[ei];ei+=1;z=accesses[0];ref=reader.prepared.read(kframe,norm,trace=False)
                    req(z.path=='session' and e['status']=='session','qualified numeric cache path')
                    req(e['pos']==pos and e['tick']==tick and list(z.selected)==e['selected'],'actual archived selected bridge/tick')
                    req(z.values.tobytes()==ref.values.tobytes() and sha(z.values)==e['output_sha'],'exact strongest uncached and archived bridge hash')
                    req(len(z.resolution.reused_pages)==e['page_hits']and len(z.resolution.evaluated_pages)==e['page_misses'],'actual archived page hit/miss parity')
                    req(z.costs.products==e['products']and z.costs.memory_macs==e['memory_macs'],'actual archived bridge work parity')
                    entry.update(bridge_sha=sha(z.values),bridge_selected=list(z.selected),bridge_g=norm.tolist(),cache_hits=len(z.resolution.reused_pages),cache_misses=len(z.resolution.evaluated_pages),payload=z.resolution.cached_payload_bytes,products=z.costs.products,memory_macs=z.costs.memory_macs)
                req(adapter.end_distribution(**pin,position=pos,tick_after=o['clock_after'],physical_frame_ticks=frame_ticks,bridge_expected=expected),'qualified replay distribution end')
                distributions.append(entry)
            req(ei==len(events),'all actual archived bridge events replayed')
            loads=a['lifecycle']['load_events'];req(bool(loads),'archived rollback callback evidence')
            req(loads[0]['tick']==obs[-1]['clock_after']and all(z['after_bridge_reads']==ei for z in loads),'archive rollback only after complete physical distribution chain')
            for l in loads:adapter.invalidate('replay actual rollback: '+l['method'])
            req(adapter.cached_payload_bytes==0 and not adapter.guard.qualified,'rollback invalidated numerical query')
            adapter.end_query();after=adapter.stats()
            out.append(dict(fixture=tag,case_id=case['case_id'],prompt=case['prompt'],distributions=distributions,archived_rollback_events=loads,rollback_payload_zero=True,
                cache_reads=after['cached_reads']-before['cached_reads'],uncached_reads=after['uncached_reads']-before['uncached_reads'],page_hits=after['page_hits']-before['page_hits'],page_misses=after['page_misses']-before['page_misses']))
    req(adapter.cached_payload_bytes==0 and adapter.stats()['refusals']==0,'no archive refusal and no live payload')
    return dict(seed=seed,status='complete_detached_replay',new_physical_ticks=0,source_reconstruction_clock=clock,model_digest=model.generation.content_digest,
                prior_receipt_sha={'stable':filehash(stable),'changing':filehash(changing)},source_hash=prov['input_hash'],cases=out,stats=adapter.stats())

def summarize(rows):
    out={}
    for tag in ('stable','changing'):
        c=[x for r in rows for x in r['cases']if x['fixture']==tag];d=[v for x in c for v in x['distributions']]
        out[tag]=dict(cases=len(c),actual_archived_distributions=len(d),actual_archived_bridge_reads=sum(x['bridge_expected']for x in d),known_nonbridge=sum(not x['bridge_expected']for x in d),
            adjacent_mask_changes=sum(sum(a['mask']!=b['mask']for a,b in zip(x['distributions'],x['distributions'][1:]))for x in c),
            exact_uncached_and_archived=sum(x['exact_uncached']and x['exact_archived']for x in d),page_hits=sum(x['page_hits']for x in c),page_misses=sum(x['page_misses']for x in c),rollback_payload_zero=sum(x['rollback_payload_zero']for x in c))
    return dict(new_physical_ticks=0,fixtures=out,owners=[r['seed']for r in rows],scope='detached numerical/lifecycle replay of prior actual physical receipts, not newly generated native evidence')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--folder',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    rows=[replay(seed,a.assets,a.folder)for seed in SEEDS];a.out.write_bytes(lzma.compress(json.dumps(rows,allow_nan=False).encode(),preset=6));s=summarize(rows);a.out.with_suffix('.summary.json').write_text(json.dumps(s,indent=2));print(s)
