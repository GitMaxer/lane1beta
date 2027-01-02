"""Actual native trainer for ordered multi-token trajectories. Full-vocab free generation."""
import argparse,collections,copy,json,math,random,statistics
from pathlib import Path
import numpy as np
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.app.data import TokenizedDialogPair
from control import setup,vals
from control_fit import warm
from probe import clock,sha,wt,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
from span_credit import span_direction
from credit import project_eos
from prefix_role import variant as prefix_variant
FIXTURE={
181:(('emit red then blue','red blue'),('emit blue then red','blue red')),
182:(('emit gold then silver','gold silver'),('emit silver then gold','silver gold')),
183:(('emit north south north','north south north'),('emit south north south','south north south')),
184:(('emit left right center','left right center'),('emit right left center','right left center')),
185:(('emit dry wet dry','dry wet dry'),('emit wet dry wet','wet dry wet')),
186:(('emit warm cold warm','warm cold warm'),('emit cold warm cold','cold warm cold'))
}
HIST=[[],['outside weather'],['unrelated note','ambient silence','quiet background']]
ARMS=('native','last_eos','span_eos','span_all','span_trust','bank_span')
def free_sequence(o,c,prompt,target,history,max_tokens=None,teacher=False,extra_windows=0):
    h=c.life.hippo.episodic;loop=c.spiking_language_loop;before=clock(c);weights=wt(h);wp=sha(loop.w_projector);s0=int(loop.total_updates);rows=[];old=c._language_token_distribution
    expect=[*c.encode_text(target),c.eos_token_id];track=sorted(set(expect))
    def dist(q,prefix,pos,*args,**kw):
        r=old(q,prefix,pos,*args,**kw);ids,lg,out,_=r
        assert list(ids)==list(loop.token_ids) and torch.equal((loop.decoder_input(loop.last_features).to(loop.w_projector)@loop.w_projector).to(lg),lg)
        ix=[ids.index(t) for t in track];top=torch.topk(lg,min(10,len(ids)));y=expect[pos] if pos<len(expect) else None
        rows.append(dict(pos=pos,prefix=list(prefix),ids=track,logits=vals(lg[ix]),ranks=[1+int((lg>lg[i]).sum()) for i in ix],
                         vocab_size=len(ids),full_logit_sha=sha(lg),top=[(int(ids[i]),float(v)) for i,v in zip(top.indices,top.values)],
                         expected=y,expected_rank=(1+int((lg>lg[ids.index(y)]).sum())) if y is not None else None,expected_score=float(lg[ids.index(y)]) if y is not None else None,
                         eos_score=float(lg[ids.index(c.eos_token_id)]),features=vals(loop.last_features),read=vals(loop.decoder_input(loop.last_features)),input=sha(out.presented_input),
                         spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count),fresh=bool(loop.last_spike_nonzero),tick=clock(c),argmax=int(ids[int(lg.argmax())])))
        return r
    with c.evaluation_context():
        warm(c,history);c._language_token_distribution=dist
        try:
            if teacher:
                c.moe_cortex.release_fast_spike_adaptation()
                q,poles,_=c._prepare_language_query(prompt,c.compute_stimulus_vec64(c.encode_text(prompt)),fast=True,query_preparation_mode='consistent');q=c._decoder_query(q,poles);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.)
                for pos,y in enumerate(expect):c._language_token_distribution(q,expect[:pos],pos)
                r={}
            else:r=o.generate_response(prompt,max_tokens=max_tokens or len(expect),query_preparation_mode='consistent',mesh_recovery_extra_windows=extra_windows)
            after=clock(c)
        finally:c._language_token_distribution=old
    assert clock(c)==before and wt(h)==weights and int(loop.total_updates)==s0 and sha(loop.w_projector)==wp
    decision=r.get('selected_decoder_decision_token_ids',[]);prefix=0
    for a,b in zip(decision,expect):
        if a!=b:break
        prefix+=1
    return dict(prompt=prompt,target=target,history=history,expect=expect,decision=decision,correct=decision==expect,correct_prefix=prefix,first_correct=bool(decision and decision[0]==expect[0]),ticks=after-before,rows=rows,finish=r.get('generation_finish_reason'),teacher=teacher,extra_windows=extra_windows,recovery=r.get('mesh_recovery',{}))

def train_pair(o,c,h,loop,prompt,target,tag,arm,wave,i,updates,bank=None):
    orig_update=sl._update_projector;orig_learn=loop.learn;state={'previous':[],'scored':[],'target':None,'current':None,'pos':0}
    p=TokenizedDialogPair(tag,c.encode_text(prompt),c.encode_text(target));expected=[*p.response_ids,c.eos_token_id]
    known=sorted(set(expected));b=clock(c);s0=int(loop.total_updates);n0=len(h.episodes)
    def update(weights,features,error,gain,**kw):
        assert weights is loop.w_projector and state['target'] is not None and torch.equal(features,state['current'])
        cols=[loop.token_to_col[t] for t in known];old=weights[:,cols].detach().clone();x=features;info=dict(applied=False,rank=0,selected=0,scale=1.,self_ratio=1.)
        previous=state['previous'];old_bank=[rr for k,v in (bank or {}).items() if k!=i for rr in v] if arm=='bank_span' else []
        prior=[r['read'] for r in previous+old_bank if r['target']!=state['target']]
        if arm=='last_eos' and state['target']==c.eos_token_id and prior:
            x,applied=project_eos(features,prior[-1],alpha=.75)
            info=dict(applied=applied,rank=int(applied),selected=int(applied),scale=1.,self_ratio=float(x.double()@features.double())/max(1e-12,float(features.double()@features.double())))
        elif prior and (arm in ('span_all','span_trust','bank_span') or (arm=='span_eos' and state['target']==c.eos_token_id)):
            x,info=span_direction(features,prior,alpha=1.,restore_current=True,cap=2.5,trust=arm in ('span_trust','bank_span'))
        r=orig_update(weights,x,error,gain,**kw);new=weights[:,cols].detach().clone()
        rec=dict(wave=wave,i=i,pos=state['pos'],target=state['target'],tick=clock(c),info=info,ids=known,gain=float(gain),optimizer=kw.get('optimizer'),decay=kw.get('weight_decay'),
                 current=vals(features),projected=vals(x),change_norm=float((x-features).norm()),update_norm=float((new-old).norm()),prior=[],current_logits_before=vals(features@old),current_logits_after=vals(features@new),bank_inputs=len(old_bank),bank_prior=[])
        for rr in previous:
            prev=rr['read'];j=known.index(rr['target']);t=known.index(state['target'])
            rec['prior'].append(dict(pos=rr['pos'],target=rr['target'],same_label=rr['target']==state['target'],dot_before=float(prev.double()@features.double()),dot_after=float(prev.double()@x.double()),
                                     margin_before=float(prev@(old[:,j]-old[:,t])),margin_after=float(prev@(new[:,j]-new[:,t]))))
        for rr in old_bank:
            prev=rr['read'];j=known.index(rr['target']) if rr['target'] in known else None;t=known.index(state['target'])
            if j is not None:rec['bank_prior'].append(dict(pos=rr['pos'],target=rr['target'],same_label=rr['target']==state['target'],dot_before=float(prev.double()@features.double()),dot_after=float(prev.double()@x.double()),
                                     margin_before=float(prev@(old[:,j]-old[:,t])),margin_after=float(prev@(new[:,j]-new[:,t]))))
        updates.append(rec);return r
    def learn(co,target_token,*args,**kw):
        assert state['pos']<len(expected) and int(target_token)==expected[state['pos']]
        state['target']=int(target_token);state['current']=loop.decoder_input(loop.last_features).detach().clone()
        n=len(updates);r=orig_learn(co,target_token,*args,**kw)
        if len(updates)==n+1 and r.get('loss_status')=='scored':
            receipt=dict(read=state['current'].clone(),target=int(target_token),pos=state['pos']);state['scored'].append(receipt)
            if int(target_token)!=c.eos_token_id:state['previous'].append(receipt)
        state.update(target=None,current=None,pos=state['pos']+1);return r
    loop.learn=learn;sl._update_projector=update
    try:r=o.train_wave_with_neuromodulator_reward([p],wave,training_modules='joint',query_preparation_mode='consistent')
    finally:loop.learn=orig_learn;sl._update_projector=orig_update
    st=r['pair_training_statuses'][0];accepted=len(h.episodes)-n0;assert accepted==st['module_updates']['hippocampus']
    owner=None
    if accepted:
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*p.stimulus_ids,-1,*p.response_ids,c.eos_token_id]))
        owner=dict(eid=eid,source=prompt,target=target)
    if bank is not None and arm=='bank_span' and len(state['scored'])==len(expected):bank[i]=state['scored']
    return dict(wave=wave,i=i,before=b,after=clock(c),sll=int(loop.total_updates)-s0,accepted=accepted,status=st['training_status'],scored_steps=state['pos'],bank_size=sum(len(v) for v in (bank or {}).values()),owner=owner)
def run(a,seed,arm,return_core=False):
    o,c=setup(a,seed);h=c.life.hippo.episodic;loop=c.spiking_language_loop;fixture=FIXTURE[seed];
    if getattr(a,'prefix_role',False):c._language_token_components=prefix_variant(c._language_token_components)
    records=[];updates=[];measures=[];owners=[];bank={}
    lengths=[len(c.encode_text(t)) for _,t in fixture];assert len(set(lengths))==1 and lengths[0]>=2
    for wave in range(1,a.waves+1):
        for i in ((0,1) if wave%2 else (1,0)):
            p,t=fixture[i];r=train_pair(o,c,h,loop,p,t,'wave16-sequence-'+str(i),arm,wave,i,updates,bank);records.append(r)
            if r['owner'] is not None:owners.append(r['owner'])
        if wave in (1,4,8,a.waves):
            m=[free_sequence(o,c,*fixture[i],[]) for i in (0,1)];measures.append(dict(wave=wave,rows=m))
            print('wave',seed,arm,wave,[x['decision'] for x in m],[x['correct_prefix'] for x in m],flush=True)
    final=[free_sequence(o,c,*fixture[i],hist) for hist in HIST for i in (0,1)]
    teacher=[free_sequence(o,c,*fixture[i],hist,teacher=True) for hist in HIST for i in (0,1)]
    print('final',seed,arm,[x['decision'] for x in final],sum(x['correct'] for x in final),flush=True)
    result=dict(seed=seed,arm=arm,prefix_role=getattr(a,'prefix_role',False),fixture=fixture,length=lengths[0],waves=a.waves,training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for m in measures for x in m['rows'])+sum(x['ticks'] for x in final+teacher),
          sll=int(loop.total_updates),verified_owners=len(owners),owners=owners,public_calls=sum(len(m['rows']) for m in measures)+len(final),teacher_calls=len(teacher),training=records,updates=updates,measurements=measures,final=final,teacher=teacher,accepted=all(x['correct'] for x in final))
    return (o,c,result) if return_core else result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--waves',type=int,default=12);p.add_argument('--prefix-role',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed,a.arm);(a.dir/f'sequence_{a.seed}_{a.arm}{"_prefix" if a.prefix_role else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
