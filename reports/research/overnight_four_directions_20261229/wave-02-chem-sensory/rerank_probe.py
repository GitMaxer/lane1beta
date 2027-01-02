"""Apply detached admission to actual DHT top-five receipts; test duplicates."""
import argparse,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,core
from rerank import admit_returned
from ziwago.organism.trainer_handoff import runtime_source_sha256

def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    small=json.loads(a.small.read_text());scale=json.loads(a.scale.read_text());orig=json.loads(a.original.read_text())
    rows=[];dup=[]
    for name,obj,arms,owners in [('small',small,('anchor',),obj_owners(small,'index_owners')),('scale',scale,('raw_anchor','span_anchor'),obj_owners(scale,'owners'))]:
        for x in obj['rows']:
            for arm in arms:
                own=owners[x['seed']];value=x[arm]
                if name=='small':
                    matching=x['matching_anchor_ids']
                    # Text source is independently observed in the actual query.
                    # Its exact BPE IDs are deterministically recomputed with public assets by source core.
                    # Small experiment already recorded per-query anchor digest and text.
                    # Use exact IDs from the physical observation, not the selected owner.
                    raw_obs=next(q for q in (orig['rows'] if x['known'] else small['new_observations']) if q['seed']==x['seed'] and q['source']==x['source'] and q['arm']==x['arm'])
                    ids=raw_obs['ids']
                else:matching=value['matching_anchor_ids'];ids=x['ids']
                selected=admit_returned(value['ids'],matching,ids,{int(k):v['ids'] for k,v in own.items()})
                rows.append(dict(bank=name,seed=x['seed'],known=x['known'],source=x['source'],arm=x['arm'],tick=x['tick'],index=arm,target=x['target'],returned=value['ids'],matching=matching,selected=selected,correct=selected is not None and selected==x['target']))
    # Multiple same-source observations with distinct measured contexts.
    # Both are real physical captures; an anchor alone is not unique.
    for seed in (71,72):
        c=core(a,seed);dht=c.life.hippo.episodic.vsa_dht
        src=0
        rr=[r for r in orig['rows'] if r['seed']==seed and r['source']==src and r['arm'] in ('central','vigilance_low')]
        anchor=small['index_owners'][0 if seed==71 else 1]['owners']['0']['code']
        own={};matches=[]
        for r in rr:
            codes=[tuple(anchor),*[tuple(x) for x in r['ticks'][0]['codes'][1:]]]
            ep=dht.store_composite_episode(codes,salience=.5,ca1_mismatch=.1)
            own[ep]=r['ids'];matches.append(ep)
        q=[tuple(anchor),*[tuple(x) for x in rr[0]['ticks'][0]['codes'][1:]]]
        returned=dht.retrieve_multiprobe(q,ca1_mismatch=.35,top_k=5)['top_episode_ids']
        sel=admit_returned(returned,matches,rr[0]['ids'],own)
        dup.append(dict(seed=seed,owners=own,matching=matches,returned=returned,selected=sel))
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),physical_ticks=0,rows=rows,duplicate_owner=dup),f,indent=2,allow_nan=False);f.write('\n')
def obj_owners(o,n):return {x['seed']:x['owners'] for x in o[n]}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--small',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
