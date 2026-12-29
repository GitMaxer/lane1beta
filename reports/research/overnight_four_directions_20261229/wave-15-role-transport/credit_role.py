import argparse,copy,json
from pathlib import Path
import torch
from credit_probe import run as train_credit
from control import WORDS,PROMPTS
from control_fit import free
from live import train_context,query,DUMMY,NOVEL
from scoped import ScopedLedger
from probe import clock,sha,PIN
def run(a,seed):
    a.alpha=.75;a.restore_current=False
    o,c,ctrl=train_credit(a,seed,return_core=True);h=c.life.hippo.episodic
    native=[]
    for i,ep in enumerate(h.episodes):
        matches=[]
        for j,(p,word) in enumerate(zip(PROMPTS[seed],WORDS[seed])):
            key=':'.join(map(str,[*c.encode_text(p),-1,*c.encode_text(word),c.eos_token_id]))
            if ep[5]['key']==key:matches.append(p)
        assert len(matches)==1
        native.append(dict(eid=ep[5]['dht_episode_id'],source=matches[0],history=None))
    # Do not silently skip failed gate; report outcome and retain actual control denominator.
    if not ctrl['accepted']:
        return dict(seed=seed,eligible=False,control=ctrl,physical_ticks=ctrl['physical_ticks'],training_ticks=ctrl['training_ticks'],sll=ctrl['sll'],verified_owners=ctrl['verified_owners'],public_calls=ctrl['public_calls'],queries=[])
    wbefore=sha(c.spiking_language_loop.w_projector);hf=copy.deepcopy(h)
    owners,data,train=train_context(o,c,h,hf,seed,'hippocampus',dict(owners=native),a.event_mode);wafter=sha(c.spiking_language_loop.w_projector);assert wbefore==wafter
    idx=ScopedLedger(h,c._id_to_token_raw,owners,a.event_mode);post_controls=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],[]) for i in (0,1)]
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    words=[c.encode_text(w)[0] for w in WORDS[seed]];plan=[]
    for w in data:
        if w['kind']=='known':
            hs=[r['text'] for r in w['history']];target=w['response_id'];opp=words[1-words.index(target)]
            plan.append((w['source'],hs,'exact',w['eid'],target,opp))
            if w['order']==0:plan.append((w['source'],[NOVEL,hs[-1]],'unknown_history',None,None,None))
    plan.extend([('shared conditional source',[DUMMY,NOVEL],'ambiguous',None,None,None),('unknown source',[DUMMY,NOVEL],'unknown_source',None,None,None)])
    rows=[]
    for i,(src,hist,variant,owner,target,opp) in enumerate(plan):
        g=[query(o,c,h,hf,idx,src,hist,arm,variant,target,opp,max_tokens=2) for arm in ('stock','guard','memory_off','head','head_gain')]
        for r in g:r.update(seed=seed,i=i,target_owner=owner,target=target,opposite=opp)
        for r in g[1:]:
            a0=[e for e in g[0]['events'] if e['phase']=='source'];a1=[e for e in r['events'] if e['phase']=='source']
            assert len(a0)==len(a1)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(a0,a1))
        rows.extend(g);print('credit role',seed,i,len(plan),variant,[r['decoder'] for r in g],flush=True)
    return dict(seed=seed,eligible=True,event_mode=a.event_mode,control=ctrl,post_controls=post_controls,training=train|dict(projector_before=wbefore,projector_after=wafter),owners=data,queries=rows,
                training_ticks=clock(c),physical_ticks=clock(c)+(ctrl['physical_ticks']-ctrl['training_ticks'])+sum(r['ticks'] for r in rows+post_controls),sll=int(c.spiking_language_loop.total_updates),
                verified_owners=len(owners),public_calls=ctrl['public_calls']+len(rows)+len(post_controls)+(2*len(data)+sum(len(q['history']) for q in rows) if a.event_mode else 0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--event-mode',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed);(a.dir/f'credit_role_{a.seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
