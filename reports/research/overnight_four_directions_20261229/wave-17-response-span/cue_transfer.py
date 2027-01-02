"""Actual qualified Wave16 conditional position lease with explicit prefix lane only."""
import argparse,copy,json,types
from pathlib import Path
import torch
from sequence import run,FIXTURE,HIST,free_sequence
from position_transfer import train_conditional,FAMILIES,DUMMY,NOVEL
from scoped import ScopedLedger
from trajectory_live import trajectory_query
from probe import clock,sha,PIN
from span_cue import variant
from ziwago.organism.trainer_handoff import runtime_source_sha256

def evaluate(a,seed,mode):
    a.waves=4 if mode=='early' else 12;a.prefix_role=mode=='early';arm='bank_span' if seed==182 else 'span_trust';extra=int(mode=='recovery')
    o,c,base=run(a,seed,arm,return_core=True);h=c.life.hippo.episodic;l=c.spiking_language_loop;old=c._language_token_components
    controls=[free_sequence(o,c,*FIXTURE[seed][i],hist,extra_windows=extra) for hist in HIST for i in (0,1)] if extra else base['final'];assert all(x['correct'] for x in controls)
    event_mode=seed==184;hf=copy.deepcopy(h);owners,data,positions,train=train_conditional(o,c,h,hf,seed,base,event_mode);idx=ScopedLedger(h,c._id_to_token_raw,owners,event_mode=event_mode)
    post=[]
    for i,(prompt,target) in enumerate(FIXTURE[seed]):
        for hist in HIST:
            for kind in ('stock','canonical_last','ordered_byte'):
                rec=[]
                if kind!='stock':c._language_token_components=variant(types.MethodType(type(c)._language_token_components,c),kind,rec)
                try:q=free_sequence(o,c,prompt,target,hist,extra_windows=extra)
                finally:c._language_token_components=old
                post.append(dict(q,kind=kind,i=i,references=rec))
    c.learning_enabled=False;c.life.learning_enabled=False;l.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    plan=[]
    for w in data:
        if w['kind']=='known':
            hs=[x['text'] for x in w['history']];expected=w['response'];opp=c.encode_text(FIXTURE[seed][1-w['order']][1])[0]
            plan.append((w['source'],hs,'exact',w['eid'],expected,opp))
            if w['order']==0:
                plan.append((w['source'],[DUMMY,*hs],'leading',w['eid'],expected,opp));plan.append((w['source'],[NOVEL,hs[-1]],'unknown_history',None,None,None))
    plan.extend([('shared conditional source',[DUMMY,NOVEL],'ambiguous',None,None,None),('unknown source',[DUMMY,NOVEL],'unknown_source',None,None,None),(data[0]['source'],[x['text'] for x in data[0]['history']],'gap',None,None,None)])
    queries=[]
    for i,(src,hist,typ,eid,expect,opp) in enumerate(plan):
        group=[]
        for kind in ('stock','canonical_last','ordered_byte'):
            r=[]
            if kind!='stock':c._language_token_components=variant(types.MethodType(type(c)._language_token_components,c),kind,r)
            try:q=trajectory_query(o,c,h,hf,idx,src,hist,'position_lease',typ,expect[0] if expect else None,opp,max_tokens=len(expect) if expect else len(base['final'][0]['expect']),expected=expect,position_rows=positions,extra_windows=extra)
            finally:c._language_token_components=old
            q.update(kind=kind,i=i,expected_owner=eid,expected=expect,references=r);group.append(q)
        for x in group[1:]:
            s=[e for e in group[0]['events'] if e['phase']=='source'];t=[e for e in x['events'] if e['phase']=='source'];assert len(s)==len(t)==2 and all(all(p[k]==q[k] for k in ('input','ec','dg','ca3','context','mesh')) for p,q in zip(s,t))
        queries.extend(group);print('cue transfer',seed,mode,i,typ,[(q['kind'],q['decoder']) for q in group],flush=True)
    p=sum(x['ticks'] for x in post+queries);cl=sum(x['ticks'] for x in controls) if extra else 0
    return dict(seed=seed,mode=mode,control=base,controls=controls,post_controls=post,train=train,owners=data,queries=queries,training_ticks=clock(c),physical_ticks=base['physical_ticks']+train['ticks']+p+cl,sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+(len(controls) if extra else 0)+len(post)+len(queries)+train['public_calls']+(sum(len(q['history']) for q in queries) if event_mode else 0),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['standard','early','recovery'],required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed,a.mode);(a.dir/f'cue_transfer_{a.seed}_{a.mode}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
