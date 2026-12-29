"""Actual admitted native owners + detached source-reference recurrence/shard2 index."""
import argparse,copy,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from drift import train,generation,reference
from probe import clock,sha,wt,PIN
from competition import *
from local_rules import storkey,variant

def frozen_index(dht,owners,code_by_eid=None):
    idx=SBCVSAShardedHippocampus(n_shards=dht.n_shards,n_blocks=dht.n_blocks,block_len=dht.block_len,
            shard_capacity=dht.shard_capacity,n_lsh_buckets=dht.n_lsh_buckets)
    idx.role_codes=copy.deepcopy(dht.role_codes)
    for eid in owners:
        codes=list(dht.episode_slot_codes[eid])
        if code_by_eid is not None:codes[2]=code_by_eid[eid]
        sal=dht.episodes_vsa[eid][1];concepts=dht.episode_to_concepts.get(eid)
        new=idx.store_composite_episode(codes,salience=sal,ca1_mismatch=.1,concepts=concepts)
        assert new==eid
        bound=idx.episodes_vsa[eid][0]
        assert [idx.unbind(bound[i],idx.role_codes[i]) for i in range(idx.n_shards)]==codes
    return idx
def run(a,seed,group):
    o,data,ref_rows,unknown,_=train(a,seed,group);c=o.core_organism;h=c.life.hippo.episodic;dht=h.vsa_dht
    n0=h.n_stored;t0=clock(c);sll=int(c.spiking_language_loop.total_updates);weights=wt(h)
    native_codes=copy.deepcopy(dht.episode_slot_codes);owners=[r['eid'] for r in data]
    assert owners==list(range(len(data))) and set(dht.episodes_vsa)==set(owners)
    owner_rows={r['eid']:r for r in data}
    ids={r['eid']:tuple(c.encode_text(r['prompt'])) for r in data}
    for r in data:
        eid=r['eid'];ep=h.episodes[eid]
        assert h.check_language_owner_addresses([(eid,ep,eid)])[eid]
        assert tuple(tuple(x) for x in r['frames'][-1]['codes'])==dht.episode_slot_codes[eid]
    copy_native=frozen_index(dht,owners)
    models={}
    for name,xx in ref_rows.items():
        x=torch.stack(xx);b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,[r['prompt'] for r in data])
        st=variant(b,w=storkey(x))
        codes={eid:dht.vector_to_block_code((b.anchors[i]>0).float(),2) for i,eid in enumerate(owners)}
        models[name]=(b,st,codes,frozen_index(dht,owners,codes))
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    rows=[]
    for i,txt in enumerate([r['prompt'] for r in data]+[p for _,p in unknown]):
        with c.evaluation_context():native=generation(o,txt)
        assert clock(c)==t0 and wt(h)==weights and h.n_stored==n0 and int(c.spiking_language_loop.total_updates)==sll and dht.episode_slot_codes==native_codes
        p=native['prep']['frames'][-1];codes=[tuple(x) for x in p['codes']]
        baseline=copy_native.retrieve_multiprobe(codes,ca1_mismatch=p['mismatch'],top_k=5)
        assert baseline==p['direct_dht']
        target=owners[i] if i<len(owners) else None
        row=dict(seed=seed,index=i,source=txt,owner=target,native=baseline,live=p['live_recalled'],ticks=native['ticks'],arms=[])
        query_ids=tuple(c.encode_text(txt))
        for name,(b,st,rcodes,index) in models.items():
            _q,ref=reference(c,h,txt,name)
            if target is not None:assert sha(ref['cue'])==data[i]['references'][name]['cue_sha']
            for noise in (0.,.20,.50):
                z=noisy(ref['cue'],noise,seed*10000+i)
                pr,_,_=retrieve(b,z,6,'source_proj');sr,_,_=retrieve(st,z,6,'source_proj')
                for m,y in [('pre',(bipolar(z)>0).float()),('projector',pr),('storkey',sr)]:
                    k=copy.copy(codes);k[2]=dht.vector_to_block_code(y,2)
                    rr=index.retrieve_multiprobe(k,ca1_mismatch=p['mismatch'],top_k=5)
                    # Verify only candidates actually returned by the native scorer.
                    matches=[eid for eid in rr['top_episode_ids'] if rcodes[eid]==k[2]]
                    source_owned=[eid for eid in matches if ids[eid]==query_ids]
                    gate=source_owned[0] if len(source_owned)==1 and len(matches)==1 else None
                    assert all(eid in owner_rows for eid in rr['top_episode_ids'])
                    row['arms'].append(dict(reference=name,noise=noise,mode=m,result=rr,ref_code=list(k[2]),matching_candidates=matches,verified=gate,
                                             score=score(y,b.anchors,i if target is not None else None)))
        rows.append(row);print('shadow',seed,i,flush=True)
    return dict(seed=seed,group=group,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in rows),sll=sll,owners=len(owners),
                native_size=dht.index_size(),aux_sizes={k:v[3].index_size() for k,v in models.items()},
                unique_reference_codes={k:len(set(v[2].values())) for k,v in models.items()},rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((149,'base'),(150,'heldout')):
        r=run(a,seed,group);(a.dir/f'shadow_{seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
