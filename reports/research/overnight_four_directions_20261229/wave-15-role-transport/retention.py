import argparse,copy,json
from pathlib import Path
import torch
from control import controls,PROMPTS,WORDS
from control_fit import fit,free
from live import train_context,query
from scoped import ScopedLedger
from probe import clock,sha,wt,PIN
def run(a):
    seed=177;o,c,ctrl=controls(a,seed);h=c.life.hippo.episodic;loop=c.spiking_language_loop
    cal=fit(o,c,seed);assert cal['accepted']
    # Preserve exact real local training checkpoint, not a reconstruction.
    pre=loop.w_projector.detach().clone();before_sha=sha(pre);hf=copy.deepcopy(h)
    owners,data,train=train_context(o,c,h,hf,seed,'joint',ctrl);idx=ScopedLedger(h,c._id_to_token_raw,owners)
    post=loop.w_projector.detach().clone();after_sha=sha(post);assert before_sha!=after_sha
    ids=[c.encode_text(w)[0] for w in WORDS[seed]]+[c.eos_token_id];cols=[loop.token_to_col[t] for t in ids]
    mask=torch.ones(len(loop.token_ids),dtype=torch.bool);mask[cols]=False
    delta=post-pre;drift=dict(before=before_sha,after=after_sha,all_norm=float(delta.norm()),supported_norm=float(delta[:,cols].norm()),unsupported_norm=float(delta[:,mask].norm()))
    t0=clock(c);s0=int(loop.total_updates);weights=wt(h);groups=[]
    for arm in ('post_joint','restore_supported','restore_all'):
        loop.w_projector.copy_(post)
        if arm=='restore_supported':loop.w_projector[:,cols]=pre[:,cols];assert torch.equal(loop.w_projector[:,mask],post[:,mask])
        if arm=='restore_all':loop.w_projector.copy_(pre)
        ctl=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],[]) for i in (0,1)]
        rows=[]
        for w in [x for x in data if x['kind']=='known' and x['family']==0]:
            target=w['response_id'];opp=ids[1-ids.index(target)]
            hist=[x['text'] for x in w['history']]
            rows.append(query(o,c,h,hf,idx,w['source'],hist,'head','exact',target,opp)|dict(target_owner=w['eid'],target=target))
        groups.append(dict(arm=arm,hash=sha(loop.w_projector),control=ctl,role=rows))
        print('retention',arm,[x['decision'] for x in ctl],[x['decoder'] for x in rows],flush=True)
        assert clock(c)==t0 and int(loop.total_updates)==s0 and wt(h)==weights
    loop.w_projector.copy_(post);assert sha(loop.w_projector)==after_sha
    ref=groups[0]
    for g in groups[1:]:
        assert all(x['rows'][0]['features']==y['rows'][0]['features'] and x['rows'][0]['input']==y['rows'][0]['input'] for x,y in zip(ref['control'],g['control']))
        assert all(x['distributions'][0]['read']==y['distributions'][0]['read'] and x['distributions'][0]['input']==y['distributions'][0]['input'] for x,y in zip(ref['role'],g['role']))
    return dict(seed=seed,control=ctrl,calibration=cal,training=train,owners=data,groups=groups,drift=drift,training_ticks=t0,physical_ticks=t0+(ctrl['physical_ticks']-ctrl['training_ticks'])+cal['physical_ticks']+sum(x['ticks'] for g in groups for x in g['control']+g['role']),
                public_calls=sum(len(x['rows']) for x in ctrl['measurements'])+cal['public_calls']+sum(len(g['control'])+len(g['role']) for g in groups),sll=s0,verified_owners=len(owners))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a);(a.dir/'retention.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
