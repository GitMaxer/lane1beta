"""Actual native theta-gated structural source owner admission."""
import argparse,collections,copy,json
from pathlib import Path
import torch
from ziwago.app.data import TokenizedDialogPair
from structural import train,ref,geometry,exact
from shadow import frozen_index
from competition import *
from local_rules import storkey,variant
from multiview import rotate,dual_search,view_index
from packed import pack,flat_knn
from probe import clock,sha,wt,PIN
DUP='shared literal source key'
UNKNOWNS=['record marker 鳥','archive blue green','packet result unknown','the teacher follows the pupil','the valve is not locked','log north\nlog south','unseen café','red green blue gold']
def extend(o,hf,dat,refs):
    c=o.core_organism;h=c.life.hippo.episodic
    for answer in ('ready','done'):
        i=len(dat);s={m:ref(c,hf,DUP,m) for m in refs}
        p=TokenizedDialogPair('wave13-duplicate-'+str(i),s['detail'][2],c.encode_text(answer))
        before=clock(c);s0=int(c.spiking_language_loop.total_updates);n0=len(h.episodes)
        result=o.train_wave_with_neuromodulator_reward([p],i+1,training_modules='joint',query_preparation_mode='consistent');st=result['pair_training_statuses'][0]
        assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n0+1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*p.stimulus_ids,-1,*p.response_ids,c.eos_token_id]))
        for m in refs:refs[m].append(s[m][0].clone())
        dat.append(dict(i=i,family='duplicate',source=DUP,eid=eid,ids=p.stimulus_ids,before=before,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0))
def case(o,hf,bank,aux,alt,source,owner_ids,multiplicity,txt,i,seed,arm,warm,ledger=None):
    c=o.core_organism;life=c.life;h=life.hippo.episodic;dht=h.vsa_dht
    orig_q=c._prepare_language_query;orig_m=h.modality_codes;orig_d=dht.retrieve_multiprobe;orig_tick=life.tick
    events=[];calls=[];phase={'name':'warm','codes':None}
    cue,_,exact_ids=ref(c,hf,txt,'detail');query_ids=tuple(exact_ids)
    z=noisy(cue,.20,seed*10000+i);y,_,_=retrieve(bank,z,6,'source_proj')
    code=dht.vector_to_block_code(y,2);code_alt=dht.vector_to_block_code(rotate(y),2)
    def modality(*args,**kwargs):
        out=orig_m(*args,**kwargs)
        if phase['name']=='source':phase['codes']=tuple(tuple(x) for x in out)
        return out
    def retrieval(q,*args,**kwargs):
        actual=orig_d(q,*args,**kwargs);k=tuple(tuple(x) for x in q)
        if phase['name']=='source' and phase['codes']==k:
            mismatch=kwargs.get('ca1_mismatch',.25);topk=kwargs.get('top_k',5)
            changed=list(k);changed[2]=code
            refout=aux.retrieve_multiprobe(changed,*args,**kwargs)
            changed_alt=list(k);changed_alt[2]=code_alt
            dual=dual_search(aux,alt,changed,changed_alt,mismatch,source,y,True)
            shortlist=dual['top'][:topk]
            packed_rank=flat_knn({eid:pack(v) for eid,v in source.items()},pack(y),topk) if arm=='packed_guard' else []
            if arm=='packed_guard':shortlist=[eid for _,eid in packed_rank]
            matching=[eid for eid in shortlist if owner_ids[eid]==query_ids]
            verified=matching[0] if len(matching)==1 and multiplicity.get(query_ids,0)==1 else None
            reason='canonical_id_scope'
            if ledger is not None:verified,reason=ledger.admit(h,txt,shortlist)
            if arm=='stock':chosen=actual
            elif arm=='detail':chosen=refout
            elif arm=='packed_guard':
                accepted=[] if verified is None else [verified]
                # This is an independent full reference lane, not native shard votes.
                # Return normalized source Hamming similarity, explicitly experimental.
                ds=dict((eid,dist) for dist,eid in packed_rank)
                chosen=dict(refout,top_episode_ids=accepted,top_scores=[1-ds[eid]/128 for eid in accepted],
                            top_shard_hits=[0 for _ in accepted],inspected_records=len(source))
                chosen['speedup_vs_flat_scan']=None
            else:
                # A scope-specific exact receipt gate, not general semantic recall.
                # Preserve actual raw combined native vote score for one accepted
                # candidate; no scores from outside the inspected bucket sets.
                accepted=[] if verified is None else [verified]
                chosen=dict(refout,top_episode_ids=accepted,top_scores=[round(dual['raw_scores'][eid]/dht.n_shards,4) for eid in accepted],
                            top_shard_hits=[dual['shard_hits'][eid] for eid in accepted],inspected_records=dual['cost'])
                chosen['speedup_vs_flat_scan']=round(chosen['flat_scan_records']/dual['cost'],3) if dual['cost'] else None
            calls.append(dict(tick=h.tick_n,top_k=topk,native=actual,detail=refout,dual_top=dual['top'][:topk],candidate_shortlist=shortlist,
                              dual_cost=dual['cost'],dual_budget=dual['native_cost'],packed_rank=packed_rank,packed_scans=len(source) if arm=='packed_guard' else 0,verified=verified,reason=reason,chosen=chosen,multiplicity=multiplicity.get(query_ids,0)))
            return chosen
        return actual
    def tick(owner,x,*args,**kwargs):
        phase['codes']=None;before=clock(c);out=orig_tick(owner,x,*args,**kwargs);after=clock(c);assert after==before+1
        p=life._last_hippo
        events.append(dict(tick=after,phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),
                           context=sha(h._context_ema),recalled=list(p.recalled_episode_ids),concepts=list(p.concept_chain),theta=dict(p.theta),
                           retained=copy.deepcopy(life.hippo._language_recall)))
        return out
    def prepare(*args,**kwargs):
        phase['name']='source';out=orig_q(*args,**kwargs);phase['name']='motor';return out
    before=clock(c);weights=wt(h);sll=int(c.spiking_language_loop.total_updates);codes=copy.deepcopy(dht.episode_slot_codes)
    with c.evaluation_context():
        h.modality_codes=modality;dht.retrieve_multiprobe=retrieval;life.tick=tick;c._prepare_language_query=prepare
        try:
            q=c.compute_stimulus_vec64(c.encode_text('neutral reference warmup'))
            for _ in range(warm):life.present_fast(c,q,concepts=['neutral','reference'],hippocampal_learning_override=False)
            phase['name']='motor';r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent')
        finally:
            h.modality_codes=orig_m;dht.retrieve_multiprobe=orig_d;life.tick=orig_tick;c._prepare_language_query=orig_q
        after=clock(c);assert len(events)==after-before
    assert clock(c)==before and wt(h)==weights and dht.episode_slot_codes==codes and int(c.spiking_language_loop.total_updates)==sll
    for call in calls:
        if call['top_k']==5:
            event=next(e for e in events if e['tick']==call['tick'])
            assert event['recalled']==call['chosen']['top_episode_ids']
    return dict(seed=seed,i=i,source=txt,arm=arm,warm=warm,ticks=after-before,events=events,calls=calls,decoder=r.get('selected_decoder_decision_token_ids',[]))
def run(a,seed,group):
    o,hf,dat,refs=train(a,seed,group);extend(o,hf,dat,refs);c=o.core_organism;h=c.life.hippo.episodic;dht=h.vsa_dht
    labels=[r['source'] for r in dat];ids=[r['eid'] for r in dat];x=torch.stack(refs['detail'])
    b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,labels);bank=variant(b,w=storkey(x))
    source={eid:(b.anchors[i]>0).float() for i,eid in enumerate(ids)}
    code={eid:dht.vector_to_block_code(source[eid],2) for eid in ids}
    altcode={eid:dht.vector_to_block_code(rotate(source[eid]),2) for eid in ids}
    aux=frozen_index(dht,ids,code);alt=frozen_index(dht,ids,altcode)
    owner_ids={r['eid']:tuple(r['ids']) for r in dat};multiplicity=collections.Counter(owner_ids.values())
    assert multiplicity[tuple(exact(' '+DUP))]==2
    warm=(4-int(c.life.hippo.theta._token_index%8))%8
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    qrows=[];queries=list(dict.fromkeys(labels))+UNKNOWNS
    for i,txt in enumerate(queries):
        expected=[r['eid'] for r in dat if r['source']==txt]
        for arm in ('stock','detail','literal_guard'):
            row=case(o,hf,bank,aux,alt,source,owner_ids,multiplicity,txt,i,seed,arm,warm)
            row['expected']=expected;row['kind']='known' if len(expected)==1 else 'ambiguous' if expected else 'unknown';qrows.append(row)
        a0,a1,a2=qrows[-3:]
        for v in (a1,a2):
            l=next(e for e in a0['events'] if e['phase']=='source');r=next(e for e in v['events'] if e['phase']=='source')
            assert all(l[k]==r[k] for k in ('input','ec','dg','ca3','context'))
        print('literal live',seed,i,len(qrows),flush=True)
    return dict(seed=seed,group=group,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in qrows),sll=sll,owners=len(dat),rows=qrows,warm=warm)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((157,'base'),(158,'heldout')):
        r=run(a,seed,group);(a.dir/f'live_struct_{seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
