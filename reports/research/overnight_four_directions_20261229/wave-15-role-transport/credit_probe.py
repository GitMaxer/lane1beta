"""Actual native trainer, paired EOS projector-only credit experiment."""
import argparse,json,copy
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.app.data import TokenizedDialogPair
from control import WORDS,PROMPTS,setup,measure,vals
from control_fit import free
from probe import clock,sha,wt,PIN
from credit import project_eos
def run(a,seed,return_core=False):
    o,c=setup(a,seed);h=c.life.hippo.episodic;loop=c.spiking_language_loop
    words=WORDS[seed];prompts=PROMPTS[seed];records=[];measures=[];updates=[];owners=[]
    known=[c.encode_text(w)[0] for w in words]+[c.eos_token_id]
    orig_update=sl._update_projector;orig_learn=loop.learn;state={'previous':None,'target':None,'current':None}
    def update(weights,features,error,gain,**kw):
        assert weights is loop.w_projector and state['target'] is not None
        assert torch.equal(features,state['current'])
        cols=[loop.token_to_col[t] for t in known if t in loop.token_to_col];ids=[t for t in known if t in loop.token_to_col]
        old=weights[:,cols].detach().clone();x=features;projected=False
        prior=state['previous'];content_id=state.get('previous_target')
        if state['target']==c.eos_token_id and prior is not None:
            x,projected=project_eos(features,prior,alpha=a.alpha,restore_current=a.restore_current)
        r=orig_update(weights,x,error,gain,**kw);new=weights[:,cols].detach().clone()
        rec=dict(wave=state['wave'],i=state['i'],target=state['target'],applied=projected,gain=float(gain),optimizer=kw.get('optimizer'),decay=kw.get('weight_decay'),
                 current_norm=float(features.norm()),changed_norm=float((x-features).norm()),projected_norm=float(x.norm()),delta_norm=float((new-old).norm()),current_dot_ratio=float(features.double()@x.double())/max(1e-12,float(features.double()@features.double())),current=vals(features),projected=vals(x))
        if prior is not None and content_id in ids and c.eos_token_id in ids:
            j=ids.index(content_id);e=ids.index(c.eos_token_id)
            rec.update(prior_norm=float(prior.norm()),prior_dot_before=float(prior.double()@features.double()),prior_dot_after=float(prior.double()@x.double()),
                       prior_margin_before=float(prior@(old[:,j]-old[:,e])),prior_margin_after=float(prior@(new[:,j]-new[:,e])))
        updates.append(rec);return r
    def learn(co,target_token,*args,**kw):
        state['target']=int(target_token);state['current']=loop.decoder_input(loop.last_features).detach().clone()
        n=len(updates);r=orig_learn(co,target_token,*args,**kw)
        if int(target_token)!=c.eos_token_id:
            if len(updates)==n+1 and r.get('loss_status')=='scored':state['previous']=state['current'].clone();state['previous_target']=int(target_token)
            else:state['previous']=None
        state['target']=None;state['current']=None
        return r
    for wave in range(1,13):
        for i in ((0,1) if wave%2 else (1,0)):
            p=TokenizedDialogPair('wave15-control-'+str(i),c.encode_text(prompts[i]),c.encode_text(words[i]))
            b=clock(c);s0=int(loop.total_updates);n0=len(h.episodes);state.update(previous=None,previous_target=None,wave=wave,i=i)
            loop.learn=learn;sl._update_projector=update
            try:r=o.train_wave_with_neuromodulator_reward([p],wave,training_modules='joint',query_preparation_mode='consistent')
            finally:loop.learn=orig_learn;sl._update_projector=orig_update
            st=r['pair_training_statuses'][0];accepted=len(h.episodes)-n0;assert accepted==st['module_updates']['hippocampus']
            if accepted:
                ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0];owners.append(eid)
            records.append(dict(wave=wave,i=i,before=b,after=clock(c),sll=int(loop.total_updates)-s0,accepted=accepted,status=st['training_status']))
        if wave in (1,2,4,8,12):
            m=[measure(o,c,prompts[i],words[i],words[1-i]) for i in (0,1)];measures.append(dict(wave=wave,rows=m))
            print('credit',seed,wave,[x['decision'] for x in m],[x['target_score']-x['eos_score'] for x in m],flush=True)
    probes=[[],['outside weather'],['unrelated note','ambient silence','quiet background']]
    final=[free(o,c,prompts[i],words[i],hist) for hist in probes for i in (0,1)]
    print('credit final',seed,[x['decision'] for x in final],flush=True)
    result=dict(seed=seed,alpha=a.alpha,restore_current=a.restore_current,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for m in measures for x in m['rows'])+sum(x['ticks'] for x in final),
                sll=int(loop.total_updates),verified_owners=len(owners),public_calls=sum(len(m['rows']) for m in measures)+len(final),training=records,updates=updates,measurements=measures,final=final,accepted=all(x['correct'] for x in final))
    return (o,c,result) if return_core else result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--alpha',type=float,default=1.);p.add_argument('--restore-current',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed);(a.dir/(f'credit_{a.seed}_restore.json' if a.restore_current else f'credit_{a.seed}_a{a.alpha}.json' if a.alpha!=1 else f'credit_{a.seed}.json')).write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
