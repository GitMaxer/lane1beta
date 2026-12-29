import argparse,copy,json
from pathlib import Path
import torch
from sequence import run,FIXTURE
from position_transfer import train_conditional
from trajectory_live import trajectory_query
from scoped import ScopedLedger
from probe import clock,sha,PIN
def evaluate(a):
    seed=182;a.waves=12;a.prefix_role=False
    o,c,base=run(a,seed,'bank_span',return_core=True);assert base['accepted'];h=c.life.hippo.episodic;hf=copy.deepcopy(h)
    owners,data,positions,train=train_conditional(o,c,h,hf,seed,base,False);idx=ScopedLedger(h,c._id_to_token_raw,owners)
    rows=[]
    for i,w in enumerate(x for x in data if x['kind']=='known'):
        src=w['source'];expected=w['response'];opp=c.encode_text(FIXTURE[seed][1-w['order']][1])[0];hist=[x['text'] for x in w['history']]
        g=[trajectory_query(o,c,h,hf,idx,src,hist,a,'teacher_exact',expected[0],opp,teacher=True,max_tokens=len(expected),expected=expected,position_rows=positions)
           for a in ('guard','lease','position_lease','position_mix')]
        for x in g:x.update(i=i,target_owner=w['eid'],kind='known')
        assert all(len(x['distributions'])==len(expected) and not x['decoder'] for x in g)
        rows.extend(g);print('teacher',i,[(x['arm'],[d['decision_argmax'] for d in x['distributions']]) for x in g],flush=True)
    return dict(seed=seed,control=base,positions=positions,owners=data,training=train,queries=rows,training_ticks=clock(c),physical_ticks=base['physical_ticks']+train['ticks']+sum(x['ticks'] for x in rows),
                sll=int(c.spiking_language_loop.total_updates),verified_owners=len(owners),public_calls=base['public_calls'],teacher_calls=base['teacher_calls']+len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a);(a.dir/'position_teacher.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
