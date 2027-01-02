"""Actual local projector-only content multiplicity scaling, EOS rule unchanged."""
import argparse,collections,json
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.app.data import TokenizedDialogPair
from control import setup,vals
from credit import project_eos
from actual import probe
from layout import raw
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def run(a,seed,scaled,return_core=False):
    prior=json.loads((a.dir/f'qualified_{seed}_raw_shared_suffix.json').read_text())['result'];cases=prior['cases'];prompts=['emit direction '+s['word'] if seed==180 else 'emit ordered literal '+s['word'] for s in cases]
    o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id
    freq=collections.Counter(t for x in cases for t in x['alternative']);records=[];updates=[];owners=[]
    orig_update=sl._update_projector;orig_learn=l.learn;state={}
    def update(weights,features,error,gain,**kw):
        assert weights is l.w_projector and state['target'] is not None and torch.equal(features,state['current'])
        y=state['target'];prev=state['previous'];x=features;protected=False
        if y==es and prev is not None:x,protected=project_eos(features,prev,alpha=1.,restore_current=True)
        factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor
        r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)
        updates.append(dict(wave=state['wave'],i=state['i'],target=y,position=state['pos'],tick=clock(c),original_gain=float(gain),gain=g,factor=factor,protected=protected,feature_sha=sha(features),direction_sha=sha(x),error_sha=sha(error),current_dot_ratio=float(features.double()@x.double())/max(1e-12,float(features.double()@features.double()))));return r
    def learn(co,target_token,*args,**kw):
        state['target']=int(target_token);state['current']=l.decoder_input(l.last_features).detach().clone();n=len(updates);r=orig_learn(co,target_token,*args,**kw)
        if int(target_token)!=es:
            if len(updates)==n+1 and r.get('loss_status')=='scored':state['previous']=state['current'].clone()
            else:state['previous']=None
        state.update(target=None,current=None,pos=state['pos']+1);return r
    for wave in range(1,13):
        for i in ((0,1) if wave%2 else (1,0)):
            x=cases[i];assert raw(v,x['alternative']).hex()==x['bytes_hex']
            p=TokenizedDialogPair('wave15-control-'+str(i),c.encode_text(prompts[i]),list(x['alternative']));before=clock(c);s0=int(l.total_updates);n0=len(h.episodes);state.update(previous=None,target=None,current=None,wave=wave,i=i,pos=0)
            l.learn=learn;sl._update_projector=update
            try:r=o.train_wave_with_neuromodulator_reward([p],wave,training_modules='joint',query_preparation_mode='consistent')
            finally:l.learn=orig_learn;sl._update_projector=orig_update
            st=r['pair_training_statuses'][0];accepted=len(h.episodes)-n0;assert accepted==st['module_updates']['hippocampus']
            if accepted:
                ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0];owners.append(eid)
            records.append(dict(wave=wave,i=i,before=before,after=clock(c),sll=int(l.total_updates)-s0,accepted=accepted,status=st['training_status'],credit=st['token_credit_receipts']))
        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)
    free=[];teacher=[]
    for i,x in enumerate(cases):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            y=probe(o,c,prompts[i],x['alternative']+[es],hist,False,max_tokens=5);free.append(y)
            z=probe(o,c,prompts[i],x['alternative']+[es],hist,True);teacher.append(z)
            print('frequency free',seed,scaled,i,hist,y['decisions'],y['complete'],flush=True)
    # The Wave15 evaluation probes are rollback-only and not necessary for training.
    # Same raw decisions and scored updates prove the reproduced control.
    if not scaled:
        assert [x['decisions'] for x in free]==[x['decisions'] for x in prior['free']]
        assert int(l.total_updates)==prior['sll'] and clock(c)==prior['training_ticks']
        assert [{k:z[k] for k in ('wave','i','before','after','sll','accepted','status')} for z in records]==prior['baseline']['training']
        assert [[x['logit_sha'] for x in q['rows']] for q in free]==[[x['logit_sha'] for x in q['rows']] for q in prior['free']]
    result=dict(seed=seed,scaled=scaled,cases=cases,freq=dict(freq),training=records,updates=updates,owners=owners,free=free,teacher=teacher,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in free+teacher),sll=int(l.total_updates),verified_owners=len(owners),public_calls=len(free),teacher_calls=len(teacher),projector=sha(l.w_projector))
    return (o,c,result) if return_core else result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--scaled',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed,a.scaled);(a.dir/f'frequency_{a.seed}_{"scaled" if a.scaled else "native"}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
