"""Actual native theta-gated DHT consumer with scoped source reference lane."""
import argparse,copy,json
from pathlib import Path
import torch
from drift import train,reference
from probe import clock,sha,wt,PIN
from shadow import frozen_index
from competition import *
from local_rules import storkey,variant

def case(o,bank,aux,refcode,owner_ids,txt,index,seed,arm,noise,warm):
    c=o.core_organism;life=c.life;h=life.hippo.episodic;dht=h.vsa_dht
    orig_q=c._prepare_language_query;orig_m=h.modality_codes;orig_d=dht.retrieve_multiprobe;orig_tick=life.tick
    events=[];calls=[];phase={'name':'warm','codes':None}
    _q,ref=reference(c,h,txt,'raw')
    z=noisy(ref['cue'],noise,seed*10000+index);y,_,_=retrieve(bank,z,6,'source_proj')
    auxcode=dht.vector_to_block_code(y,2)
    query_ids=tuple(c.encode_text(txt))
    def modality(*args,**kwargs):
        out=orig_m(*args,**kwargs)
        if phase['name']=='source':phase['codes']=tuple(tuple(x) for x in out)
        return out
    def retrieval(q,*args,**kwargs):
        native=orig_d(q,*args,**kwargs)
        k=tuple(tuple(x) for x in q)
        if phase['name']=='source' and phase['codes']==k:
            changed=list(k);changed[2]=auxcode
            r=aux.retrieve_multiprobe(changed,*args,**kwargs)
            chosen=r if arm=='shadow' else native
            top=list(chosen['top_episode_ids'])
            matches=[eid for eid in top if refcode[eid]==auxcode]
            verified=[eid for eid in matches if owner_ids[eid]==query_ids]
            calls.append(dict(tick=h.tick_n,phase='source',top_k=kwargs.get('top_k',5),native=native,aux=r,chosen=chosen,
                              code=list(auxcode),matches=matches,verified=verified[0] if len(verified)==len(matches)==1 else None))
            return chosen
        return native
    def tick(owner,x,*args,**kwargs):
        phase['codes']=None;before=clock(c);out=orig_tick(owner,x,*args,**kwargs);after=clock(c)
        assert after==before+1
        p=life._last_hippo;f=out.zone_event_frames[0]
        events.append(dict(tick=after,phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),
                           context=sha(h._context_ema),mesh=sha(f.mesh_activity),recalled=list(p.recalled_episode_ids),scores=list(p.recall_scores),
                           theta=dict(p.theta),novelty=float(p.hippo.vta_da_burst)))
        return out
    def prep(*args,**kwargs):
        phase['name']='source';out=orig_q(*args,**kwargs);phase['name']='motor';return out
    t0=clock(c);w=wt(h);sll=int(c.spiking_language_loop.total_updates);native_codes=copy.deepcopy(dht.episode_slot_codes)
    with c.evaluation_context():
        h.modality_codes=modality;dht.retrieve_multiprobe=retrieval;life.tick=tick;c._prepare_language_query=prep
        try:
            q=c.compute_stimulus_vec64(c.encode_text('neutral reference warmup'))
            for _ in range(warm):life.present_fast(c,q,concepts=['neutral','reference'],hippocampal_learning_override=False)
            phase['name']='motor';r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent')
        finally:
            h.modality_codes=orig_m;dht.retrieve_multiprobe=orig_d;life.tick=orig_tick;c._prepare_language_query=orig_q
        t1=clock(c);assert len(events)==t1-t0 and wt(h)==w
    assert clock(c)==t0 and wt(h)==w and dht.episode_slot_codes==native_codes and int(c.spiking_language_loop.total_updates)==sll
    for call in calls:
        if call['top_k']==5:
            event=next(e for e in events if e['tick']==call['tick'])
            assert event['recalled']==call['chosen']['top_episode_ids']
    return dict(seed=seed,index=index,source=txt,arm=arm,noise=noise,warm=warm,ticks=t1-t0,calls=calls,events=events,
                decoder=r.get('selected_decoder_decision_token_ids',[]))

def run(a,seed,group):
    o,data,refs,unknown,_=train(a,seed,group);c=o.core_organism;h=c.life.hippo.episodic;dht=h.vsa_dht
    labels=[r['prompt'] for r in data];ids=[r['eid'] for r in data]
    x=torch.stack(refs['raw']);b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,labels)
    bank=variant(b,w=storkey(x))
    refcode={eid:dht.vector_to_block_code((bank.anchors[i]>0).float(),2) for i,eid in enumerate(ids)}
    aux=frozen_index(dht,ids,refcode);owner_ids={eid:tuple(c.encode_text(labels[i])) for i,eid in enumerate(ids)}
    # Land just before natural retrieval half-cycle by real neutral token events.
    theta=c.life.hippo.theta
    assert theta.mode=='token' and theta.cycle_steps==8.
    warm=(4-int(theta._token_index%8))%8
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    rows=[]
    for i,txt in enumerate(labels+[p for _,p in unknown]):
        for arm in ('stock','shadow'):
            r=case(o,bank,aux,refcode,owner_ids,txt,i,seed,arm,.20,warm)
            r['owner']=ids[i] if i<len(ids) else None;rows.append(r)
        # The first prep tick's source/EC/DG/CA3 identity exactly unchanged by
        # downstream address retrieval; later physical differences measured.
        l,r=rows[-2:];l0=next(e for e in l['events'] if e['phase']=='source');r0=next(e for e in r['events'] if e['phase']=='source')
        assert all(l0[k]==r0[k] for k in ('input','ec','dg','ca3','context'))
        print('live lane',seed,i,len(rows),len(l['calls']),len(r['calls']),flush=True)
    return dict(seed=seed,group=group,warm=warm,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in rows),sll=sll,owners=len(ids),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((151,'base'),(152,'heldout')):
        r=run(a,seed,group);(a.dir/f'live_{seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
