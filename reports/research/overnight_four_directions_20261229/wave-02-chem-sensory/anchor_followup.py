"""Detached native DHT reference-shard experiment + unknown source controls."""
import argparse,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,SOURCES,digest,thash,core,case
from ziwago.organism.trainer_handoff import runtime_source_sha256
UNKNOWN=('archive identifier 鳥','archive identifier +8','archive identifier -8','archive identifier 🟢','The mechanic follows the pilot.','The pilot follows the mechanic.','The copper switch was active.','The silver switch is not active.')
@torch.no_grad()
def anchor(c,text):
    ids=tuple(c.encode_text(text));q=c.compute_stimulus_vec64(list(ids))
    h=c.life.hippo.episodic
    x=torch.nn.functional.pad(q.unsqueeze(0),(0,max(0,h.cfg.n_ec-q.numel())))[:,:h.cfg.n_ec]
    v=h.encode_ec(h._prepare_waking_ec(x))
    return ids,thash(q),h.vsa_dht.vector_to_block_code(v,0),thash(v)
def query(dht,codes,mismatch):
    r=dht.retrieve_multiprobe([tuple(x) for x in codes],ca1_mismatch=mismatch,top_k=5)
    return dict(ids=r['top_episode_ids'],scores=r['top_scores'],probes=r['n_probes_used'],inspected=r['inspected_records'])
@torch.no_grad()
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    old=json.loads(a.receipt.read_text());assert old['source']==PIN and old['physical_ticks']==256
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];new=[];captures=[]
    for seed in (71,72):
        c=core(a,seed);base=core(a,seed);modified=core(a,seed)
        stock=base.life.hippo.episodic.vsa_dht;candidate=modified.life.hippo.episodic.vsa_dht
        reference=sorted([x for x in old['rows'] if x['seed']==seed and x['arm']=='central'],key=lambda x:x['source'])
        by_owner={}
        for rr in reference:
            i=rr['source'];ids,qsha,code,vsha=anchor(c,SOURCES[i]);assert qsha==rr['source_sha']
            dynamic=[tuple(x) for x in rr['ticks'][0]['codes']]
            orig=stock.store_composite_episode(dynamic,salience=.5,ca1_mismatch=.1)
            changed=candidate.store_composite_episode([code,*dynamic[1:]],salience=.5,ca1_mismatch=.1)
            assert orig==changed
            by_owner[orig]=dict(source=i,ids=ids,code=code,anchor_sha=vsha)
        captures.append(dict(seed=seed,owners=by_owner))
        def evaluate(rr,text,known):
            ids,qsha,code,vsha=anchor(c,text);assert rr['source_sha']==qsha
            target=next((k for k,v in by_owner.items() if v['source']==rr['source']),None) if known else None
            for t in rr['ticks']:
                dyn=t['codes'];raw=query(stock,dyn,.35);alt=query(candidate,[code,*dyn[1:]],.35)
                unique=[i for i,v in by_owner.items() if v['code']==code]
                picked=alt['ids'][0] if alt['ids'] else None
                code_gate=picked is not None and unique==[picked]
                source_gate=code_gate and tuple(by_owner[picked]['ids'])==ids
                rows.append(dict(seed=seed,known=known,text=text,source=rr['source'],arm=rr['arm'],tick=t['tick'],target=target,raw=raw,anchor=alt,matching_anchor_ids=unique,code_gate=code_gate,source_gate=bool(source_gate),source_anchor_sha=vsha))
        for rr in old['rows']:
            if rr['seed']==seed:evaluate(rr,SOURCES[rr['source']],True)
        for i,text in enumerate(UNKNOWN):
            for arm in ('central','vigilance_low'):
                rr=case(a,seed,100+i,arm,text);new.append(rr);evaluate(rr,text,False)
        print(seed,'done',flush=True)
    total=sum(len(r['ticks']) for r in new)
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,unknown_texts=UNKNOWN,physical_ticks=total,sll_updates=0,index_owners=captures,rows=rows,new_observations=new),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),total)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
