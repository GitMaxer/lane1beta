"""Independent native unambiguous production controls; no conditional associations."""
import argparse,copy,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from probe import clock,sha,wt,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
def vals(x):return x.detach().float().flatten().tolist()
WORDS={175:('red','blue'),176:('gold','silver'),177:('red','blue'),178:('gold','silver'),179:('red','blue'),180:('north','south')}
PROMPTS={175:('emit color red','emit color blue'),176:('emit metal gold','emit metal silver'),177:('emit color red','emit color blue'),178:('emit metal gold','emit metal silver'),179:('emit color red','emit color blue'),180:('emit direction north','emit direction south')}
def setup(a,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    return o,o.core_organism
def measure(o,c,prompt,target,opposite):
    life=c.life;h=life.hippo.episodic;loop=c.spiking_language_loop;orig=c._language_token_distribution;rows=[];before=clock(c);s0=int(loop.total_updates);weights=wt(h)
    track=[c.encode_text(target)[0],c.encode_text(opposite)[0],c.eos_token_id]
    def distrib(q,prefix,pos,*args,**kw):
        out=orig(q,prefix,pos,*args,**kw);ids,logits,co,l5=out
        assert list(ids)==list(loop.token_ids)
        selected=[ids.index(t) for t in track];top=torch.topk(logits,min(10,len(ids)))
        rows.append(dict(pos=pos,ids=track,logits=vals(logits[selected]),vocab_size=len(ids),full_logit_sha=sha(logits),top=[(int(ids[i]),float(v)) for i,v in zip(top.indices,top.values)],
                         ranks=[1+int((logits>logits[i]).sum()) for i in selected],features=vals(loop.last_features),input=sha(co.presented_input),spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count)))
        return out
    with c.evaluation_context():
        c._language_token_distribution=distrib
        try:r=o.generate_response(prompt,max_tokens=1,query_preparation_mode='consistent');after=clock(c)
        finally:c._language_token_distribution=orig
    assert clock(c)==before and int(loop.total_updates)==s0 and wt(h)==weights
    p=rows[0];ids=p['ids'];logits=p['logits'];tid=c.encode_text(target)[0];opp=c.encode_text(opposite)[0];assert all(k in ids for k in (tid,opp,c.eos_token_id))
    return dict(prompt=prompt,target=tid,opposite=opp,decision=r.get('selected_decoder_decision_token_ids',[]),ticks=after-before,rows=rows,
                target_score=logits[ids.index(tid)],opposite_score=logits[ids.index(opp)],eos_score=logits[ids.index(c.eos_token_id)])
def controls(a,seed,o=None,c=None):
    if o is None:o,c=setup(a,seed)
    prompts=PROMPTS[seed];words=WORDS[seed];assert all(len(c.encode_text(w))==1 for w in words)
    h=c.life.hippo.episodic;records=[];measurements=[];native_owners=[];training_features=[];loop=c.spiking_language_loop
    # Native local joint training. Exact repeated pairs can update SLL but not duplicate episode.
    # Alternate order deterministically to control recency. No held-out context in these prompts.
    for wave in range(1,13):
        for i in ((0,1) if wave%2 else (1,0)):
            p=TokenizedDialogPair('wave15-control-'+str(i),c.encode_text(prompts[i]),c.encode_text(words[i]))
            b=clock(c);s0=int(c.spiking_language_loop.total_updates);n0=len(h.episodes)
            old=loop.learn
            def learn(co,target_token,*args,**kwargs):
                ids=[c.encode_text(w)[0] for w in words]+[c.eos_token_id];ids=[t for t in ids if t in loop.token_to_col]
                cols=[loop.token_to_col[t] for t in ids];read=loop.decoder_input(loop.last_features).detach().clone()
                before_w=loop.w_projector[:,cols].detach().clone();pre=(read.to(before_w)@before_w).detach().clone();out=old(co,target_token,*args,**kwargs)
                after_w=loop.w_projector[:,cols].detach().clone();post=(read.to(after_w)@after_w).detach().clone()
                training_features.append(dict(wave=wave,i=i,tick=clock(c),target=int(target_token),ids=ids,read=vals(read),features=vals(loop.last_features),
                    before=vals(pre),after=vals(post),delta=vals(after_w-before_w),w_before=vals(before_w),w_after=vals(after_w),
                    input=sha(co.presented_input),status=out.get('loss_status'),spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count)))
                return out
            loop.learn=learn
            try:r=o.train_wave_with_neuromodulator_reward([p],wave,training_modules='joint',query_preparation_mode='consistent')
            finally:loop.learn=old
            st=r['pair_training_statuses'][0]
            accepted=len(h.episodes)-n0;assert accepted==st['module_updates']['hippocampus']
            if accepted:
                ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
                native_owners.append(dict(eid=eid,source=prompts[i],history=None))
            records.append(dict(wave=wave,i=i,before=b,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0,accepted=accepted,status=st['training_status']))
        if wave in (1,2,4,8,12):
            m=[measure(o,c,prompts[i],words[i],words[1-i]) for i in (0,1)];measurements.append(dict(wave=wave,rows=m))
            print('control',seed,wave,[x['decision'] for x in m],[x['target_score']-x['eos_score'] for x in m],flush=True)
            # Stop only if both actual words independently produced, not teacher-forced.
            if all(x['decision']==[x['target']] for x in m):break
    return o,c,dict(seed=seed,prompts=prompts,words=words,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for m in measurements for x in m['rows']),
                    sll=int(c.spiking_language_loop.total_updates),owners=native_owners,training=records,training_features=training_features,measurements=measurements,control_pass=all(x['decision']==[x['target']] for x in measurements[-1]['rows']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    o,c,d=controls(a,a.seed);(a.dir/f'control_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=d),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
