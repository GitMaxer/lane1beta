"""Reproduce trained multi-token checkpoint and test exact-source native trajectory scope."""
import argparse,copy,json
from pathlib import Path
import torch
from sequence import run,FIXTURE,HIST
from trajectory_live import trajectory_query
from context_live import ref_code
from scoped import ScopedLedger
from literal_ledger import row_fingerprint
from probe import clock,sha,PIN
ARMS=('stock','guard','head','lease')
def evaluate(a,seed,arm):
    o,c,base=run(a,seed,arm,return_core=True);h=c.life.hippo.episodic;hf=copy.deepcopy(h)
    owners={}
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source=next(x['source'] for x in base['owners'] if x['eid']==eid)
        assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    ledger=ScopedLedger(h,c._id_to_token_raw,owners)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    rows=[];plan=[]
    for i,(prompt,target) in enumerate(FIXTURE[seed]):
        expected=c.encode_text(target)+[c.eos_token_id];opposite=c.encode_text(FIXTURE[seed][1-i][1])[0]
        owner=next(x['eid'] for x in base['owners'] if x['source']==prompt)
        for hist in HIST:plan.append((prompt,expected,opposite,hist,owner,'known'))
    plan.append(('unseen unknown sequence',None,None,[],None,'unknown'))
    for i,(src,expected,opposite,hist,owner,kind) in enumerate(plan):
        g=[trajectory_query(o,c,h,hf,ledger,src,hist,a,kind,expected[0] if expected else None,opposite,unconditional=True,max_tokens=len(expected) if expected else 3,expected=expected) for a in ARMS]
        for x in g:x.update(seed=seed,training_arm=arm,i=i,target_owner=owner,kind=kind)
        for x in g[1:]:
            a0=[e for e in g[0]['events'] if e['phase']=='source'];a1=[e for e in x['events'] if e['phase']=='source']
            assert len(a0)==len(a1)==2 and all(all(p[k]==q[k] for k in ('input','ec','dg','ca3','context','mesh')) for p,q in zip(a0,a1))
        rows.extend(g);print('guard',seed,arm,i,[x['decoder'] for x in g],flush=True)
    total={a:sum(x['decoder']==x['expected'] for x in rows if x['arm']==a and x['expected'] is not None) for a in ARMS};print('guard total',seed,arm,total,flush=True)
    return dict(seed=seed,training_arm=arm,control=base,queries=rows,training_ticks=base['training_ticks'],physical_ticks=base['physical_ticks']+sum(x['ticks'] for x in rows),
                sll=base['sll'],verified_owners=base['verified_owners'],public_calls=base['public_calls']+len(rows),teacher_calls=base['teacher_calls'],results=total)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',required=True);p.add_argument('--waves',type=int,default=12);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed,a.arm);(a.dir/f'guard_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
