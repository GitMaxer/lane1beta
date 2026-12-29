"""Actual four-response native local frequency stress; no global corpus counts."""
import argparse,collections,json
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.app.data import TokenizedDialogPair
from control import setup
from credit import project_eos
from actual import probe
from layout import raw
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def cases(c,seed):
    v=c._id_to_token_raw;es=c.eos_token_id;inv={raw(v,[i]):i for i in v if i!=es}
    words=('night','sight','fight','bright') if seed==195 else ('the cat','the dog','the bird','the fish')
    bs=[(' '+w).encode() for w in words]
    if seed==195:
        widths=[n for n in range(1,min(map(len,bs))) if len({b[-n:] for b in bs})==1 and all(b[:-n] in inv and b[-n:] in inv for b in bs)];assert widths;n=max(widths);ids=[[inv[b[:-n]],inv[b[-n:]]] for b in bs]
    else:ids=[c.encode_text(w) for w in words]
    assert all(len(t)==2 and raw(v,t)==b for t,b in zip(ids,bs))
    return [dict(word=w,source='emit lexical label '+str(i+1),targets=t,bytes_hex=b.hex()) for i,(w,t,b) in enumerate(zip(words,ids,bs))]

def run(a,seed,arm):
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id;cs=cases(c,seed)
    freq=collections.Counter((p,t) for x in cs for p,t in enumerate(x['targets']));records=[];updates=[];owners=[];orig_update=sl._update_projector;orig_learn=l.learn;state={}
    def update(weights,features,error,gain,**kw):
        assert weights is l.w_projector and state['target'] is not None and torch.equal(features,state['current'])
        y=state['target'];pos=state['pos'];prev=state['previous'];x=features;protected=False
        if y==es and prev is not None:x,protected=project_eos(features,prev,alpha=1.,restore_current=True)
        factor=1.
        if y!=es and (arm=='all_inverse' or (arm in ('continuation_inverse','continuation_floor') and pos>0)):
            factor=1./freq[(pos,y)];factor=max(.5,factor) if arm=='continuation_floor' else factor
        g=float(gain)*factor;r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)
        updates.append(dict(wave=state['wave'],i=state['i'],target=y,position=pos,tick=clock(c),original_gain=float(gain),gain=g,factor=factor,protected=protected,feature_sha=sha(features),direction_sha=sha(x),error_sha=sha(error)));return r
    def learn(co,target_token,*args,**kw):
        state['target']=int(target_token);state['current']=l.decoder_input(l.last_features).detach().clone();n=len(updates);r=orig_learn(co,target_token,*args,**kw)
        if int(target_token)!=es:state['previous']=state['current'].clone() if len(updates)==n+1 and r.get('loss_status')=='scored' else None
        state.update(target=None,current=None,pos=state['pos']+1);return r
    for wave in range(1,13):
        for i in (range(4) if wave%2 else reversed(range(4))):
            x=cs[i];p=TokenizedDialogPair('wave17-group-'+str(i),c.encode_text(x['source']),x['targets']);before=clock(c);s0=int(l.total_updates);n0=len(h.episodes);state.update(previous=None,target=None,current=None,wave=wave,i=i,pos=0)
            l.learn=learn;sl._update_projector=update
            try:r=o.train_wave_with_neuromodulator_reward([p],wave,training_modules='joint',query_preparation_mode='consistent')
            finally:l.learn=orig_learn;sl._update_projector=orig_update
            st=r['pair_training_statuses'][0];accepted=len(h.episodes)-n0;assert accepted==st['module_updates']['hippocampus']
            if accepted:
                ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0];owners.append(eid)
            records.append(dict(wave=wave,i=i,before=before,after=clock(c),sll=int(l.total_updates)-s0,accepted=accepted,status=st['training_status'],credit=st['token_credit_receipts']))
        if wave in (1,4,8,12):print('group',seed,arm,wave,clock(c),flush=True)
    free=[];teacher=[]
    for i,x in enumerate(cs):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            y=probe(o,c,x['source'],x['targets']+[es],hist,False,max_tokens=5);free.append(y)
            z=probe(o,c,x['source'],x['targets']+[es],hist,True);teacher.append(z)
            print('group free',seed,arm,i,hist,y['decisions'],y['complete'],flush=True)
    return dict(seed=seed,arm=arm,cases=cs,freq=[dict(pos=p,target=t,count=n) for (p,t),n in freq.items()],training=records,updates=updates,owners=owners,free=free,teacher=teacher,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in free+teacher),sll=int(l.total_updates),verified_owners=len(owners),public_calls=len(free),teacher_calls=len(teacher),projector=sha(l.w_projector))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=['native','continuation_inverse','continuation_floor','all_inverse'],required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed,a.arm);(a.dir/f'group_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
