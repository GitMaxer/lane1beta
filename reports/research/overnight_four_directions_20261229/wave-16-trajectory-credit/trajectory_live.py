"""Research native physical query with an explicitly licensed trajectory scope."""
import copy,torch
from live import gain_variant,DUMMY,NOVEL
from event_live import public_observe
from context_live import observe,ref_code,history_key
from head import head_votes
from lease import make_lease,filter_native_retrieval,licensed_votes
from position import score_position,consumer_diagnostics
from probe import clock,sha,wt
from control import vals
def trajectory_query(o,c,h,hf,idx,src,hist,arm,variant,target=None,opposite=None,teacher=False,unconditional=False,max_tokens=3,expected=None,position_rows=None,extra_windows=0):
    life=c.life;dh=h.vsa_dht;loop=c.spiking_language_loop;t0=clock(c);s0=int(loop.total_updates);weights=wt(h);wp=sha(loop.w_projector);codes=copy.deepcopy(dh.episode_slot_codes)
    orig_d=dh.retrieve_multiprobe;orig_m=h.modality_codes;orig_t=life.tick;orig_p=c._prepare_language_query;orig_e=life.hippo.language_evidence
    orig_dist=c._language_token_distribution;orig_ep=c._episodic_mesh_context;orig_tdr=c._language_tdr_context_scores;orig_score=c._language_score_context
    orig_transfer=c._transmit_temporal_vector;orig_components=c._language_token_components
    phase={'name':'warm','codes':None,'onset':None,'distribution':False,'head':{},'ancestry':{},'gain':1.,'cue_role':None,'lease':None}
    events=[];calls=[];obs=[];ev=[];distributions=[];trans=[];contexts=[];tdrs=[];cue=[];source=ref_code(c,hf,src)
    def mod(*a,**kw):
        r=orig_m(*a,**kw)
        if phase['name'] in ('source','decoder'):phase['codes']=tuple(tuple(v) for v in r)
        return r
    def retrieval(q,*a,**kw):
        native=orig_d(q,*a,**kw)
        if phase['codes']!=tuple(tuple(v) for v in q):return native
        if phase['name']=='decoder' and arm in ('lease','position_native','position_lease','lease_mix','position_mix') and kw.get('top_k',5)==5:
            lease=phase['lease'];eid=lease['eid'] if lease is not None else None
            result=filter_native_retrieval(native,eid)
            calls.append(dict(tick=h.tick_n,phase='decoder',top_k=5,native=native,chosen=result,reason='native_lease_filter'))
            return result
        if phase['name']!='source':return native
        top=kw.get('top_k',5);hk=idx.key(obs,phase['onset']);hc=[x['source_code'] for x in obs[-2:]] if hk else None
        proposed=idx.rank(source,hc,k=top);owner,reason=idx.admit(h,src,obs,phase['onset'],[v[1] for v in proposed],unconditional=unconditional)
        selected=[] if owner is None else [owner];result=native if arm=='stock' else dict(native,top_episode_ids=selected,top_scores=[x[0]/1.6 for x in proposed if x[1] in selected],top_shard_hits=[0 for _ in selected],inspected_records=len(idx.owners),speedup_vs_flat_scan=None)
        if arm in ('lease','position_native','position_lease','lease_mix','position_mix') and top==5:
            phase['lease']=make_lease(h,owner,idx.version,idx.owners[owner]['fingerprint']) if owner is not None else None
            if phase['lease'] is not None:phase['lease']['score']=float(result['top_scores'][0])
        calls.append(dict(tick=h.tick_n,phase='source',top_k=top,native=native,proposed=proposed,chosen=result,reason=reason));return result
    def tick(owner,x,*a,**kw):
        phase['codes']=None;t=clock(c);r=orig_t(owner,x,*a,**kw);after=clock(c);assert after==t+1 and torch.equal(life.action_context,x);p=life._last_hippo
        z=r.zone_event_frames[0]
        events.append(dict(tick=after,phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),context=sha(h._context_ema),
                           recalled=list(p.recalled_episode_ids),retained=copy.deepcopy(life.hippo._language_recall),mesh=sha(z.mesh_activity),spikes=float(z.spikes.sum()) if hasattr(z,'spikes') else None));return r
    def prep(*a,**kw):
        phase.update(name='source',onset=clock(c)+1);r=orig_p(*a,**kw);phase['name']='decoder';return r
    def evid(out,q,prefix,**kw):
        if kw.get('return_diagnostics'):
            raw=orig_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True))
            if arm in ('position_native','position_lease','position_mix'):
                votes,head,meta=score_position(h,phase['lease'],position_rows or {},list(prefix),q,getattr(out,'predicted_next',None),raw[2],allow_lease=arm in ('position_lease','position_mix'))
                ancestry={t:[meta['eid']] for t in head};v=(votes,meta['status'],consumer_diagnostics(raw[2],meta,votes,head))
            else:
                v=licensed_votes(h,phase['lease'],list(prefix),*raw) if arm in ('lease','lease_mix') else raw
                head,ancestry=head_votes(h,list(prefix),v[0],v[2])
            phase.update(head=head,ancestry=ancestry)
            ev.append(dict(tick=clock(c),prefix=list(prefix),status=v[1],votes=v[0],head=head,head_ancestry=ancestry,diagnostics=v[2],
                           raw_status=raw[1],raw_votes=raw[0],raw_diagnostics=raw[2]));return v
        return orig_e(out,q,prefix,**kw)
    def score(ids,scores,like,*a,**kw):
        v=orig_score(ids,scores,like,*a,**kw)
        if phase['distribution']:
            if isinstance(scores,dict):selected=sorted(scores.items(),key=lambda z:(-z[1],z[0]))[:16];count=len(scores);digest=None
            else:
                z=torch.as_tensor(scores).detach().flatten();top=torch.topk(z,min(16,len(z)));selected=[(int(ids[i]),float(v)) for i,v in zip(top.indices,top.values)];count=len(z);digest=sha(z)
            contexts.append(dict(role=phase['cue_role'],kind='mapping' if isinstance(scores,dict) else 'tensor',count=count,score_digest=digest,top=selected,vector=vals(v),vector_sha=sha(v)))
        return v
    def ep(q,votes):
        phase['cue_role']='episodic'
        try:
            if arm=='memory_off':v,meta=orig_ep(q,{})
            elif arm in ('head','head_disjoint','head_gain','lease','position_native','position_lease','lease_mix','position_mix'):
                mul=float(getattr(c,'_last_pool_c_meta',{}).get('novelty_da_multiplier',1.))
                passed={token:float(v)*mul for token,v in phase['head'].items()}
                assert all(t in votes and s<=votes[t]+1e-7 for t,s in passed.items())
                phase['gain']=.5+1.5*max(0.,min(1.,max(phase['head'].values(),default=0.)))
                v,meta=orig_ep(q,passed)
                if arm in ('lease_mix','position_mix'):
                    horizon,hmeta=orig_ep(q,votes)
                    if float(v.norm())>0 and float(horizon.norm())>0:
                        v=torch.nn.functional.normalize(v+.5*horizon,dim=0);meta=dict(meta,trajectory_mix='head_plus_half_horizon')
                    elif float(horizon.norm())>0:v=horizon;meta=dict(hmeta,trajectory_mix='horizon_only')
            else:v,meta=orig_ep(q,votes)
        finally:phase['cue_role']=None
        cue.append(dict(vector=vals(v),hash=sha(v),native_votes=dict(votes),head=dict(phase['head']),meta=meta,gain=phase['gain'] if arm=='head_gain' else 1.))
        return v,meta
    def tdr(q,prefix,memory,**kw):
        if arm in ('memory_off','head_disjoint','head_gain'):
            kw=dict(kw,ablation=dict(kw.get('ablation') or {},hippo_pool=True))
        result=orig_tdr(q,prefix,memory,**kw);tdrs.append(dict(report=copy.deepcopy(c._last_tdr_report),scores=result));return result
    def transfer(v):
        r=orig_transfer(v)
        if phase['distribution']:trans.append(dict(pre=vals(v),pre_sha=sha(v),post=vals(r),post_sha=sha(r)))
        return r
    def dist(q,prefix,pos,*a,**kw):
        phase.update(distribution=True,head={},ancestry={},gain=1.)
        n0=len(trans);m0=len(contexts);e0=len(ev);t=clock(c)
        try:r=orig_dist(q,prefix,pos,*a,**kw)
        finally:phase['distribution']=False
        ids,lg,out,_=r;read=loop.decoder_input(loop.last_features);pred=(read.to(loop.w_projector)@loop.w_projector).to(lg)
        assert ids==list(loop.token_ids) and torch.equal(pred,lg)
        assert len(trans)==n0+1 and sha(out.presented_input)==trans[-1]['post_sha']
        track=sorted(set([target,opposite,c.eos_token_id]+list(expected or []))) if target is not None else [c.eos_token_id]
        cols=[ids.index(t) for t in track];contributions=[]
        for start,end in ((0,64),(64,128),(128,384),(384,512),(512,len(read))):
            if end>start:contributions.append(vals(read[start:end].to(loop.w_projector)@loop.w_projector[start:end,cols]))
        top=torch.topk(lg,min(10,len(ids)))
        rr=dict(pos=pos,prefix=list(prefix),before=t,after=clock(c),ids=track,logits=vals(lg[cols]),vocab_size=len(ids),full_logit_sha=sha(lg),
                top=[(int(ids[i]),float(v)) for i,v in zip(top.indices,top.values)],features=vals(loop.last_features),read=vals(read),input=sha(out.presented_input),
                transmit=trans[-1],contexts=contexts[m0:],evidence=ev[e0:],tdr=tdrs[-1],episodic=cue[-1],mesh_context=copy.deepcopy(c._last_mesh_context),
                spikes=int(loop.last_zonal_spike_count),winners=int(loop.last_mesh_winner_count),fresh=bool(loop.last_spike_nonzero),blocks=contributions,
                decision_argmax=ids[int(lg.argmax())])
        if target is not None:
            wanted=expected[pos] if expected is not None and pos<len(expected) else target
            ix=ids.index(wanted);io=ids.index(opposite);ie=ids.index(c.eos_token_id)
            rr.update(target=wanted,opposite=opposite,target_score=float(lg[ix]),opposite_score=float(lg[io]),eos_score=float(lg[ie]),
                      rank=1+int((lg>lg[ix]).sum()),target_minus_opposite=float(lg[ix]-lg[io]),target_minus_eos=float(lg[ix]-lg[ie]))
        distributions.append(rr);return r
    with c.evaluation_context():
        dh.retrieve_multiprobe=retrieval;h.modality_codes=mod;life.tick=tick;c._prepare_language_query=prep;life.hippo.language_evidence=evid
        c._language_token_distribution=dist;c._episodic_mesh_context=ep;c._language_tdr_context_scores=tdr;c._language_score_context=score;c._transmit_temporal_vector=transfer
        if arm=='head_gain':c._language_token_components=gain_variant(orig_components,lambda:phase['gain'])
        try:
            pad=(4-int(life.hippo.theta._token_index%8)-len(hist)*(3 if idx.event_mode else 1)-(variant=='gap'))%8
            for _ in range(pad):observe(c,hf,DUMMY)
            for i,text in enumerate(hist):
                if variant=='gap' and i==1:observe(c,hf,DUMMY)
                if idx.event_mode:
                    # Earlier public events must be native in ALL later arms.
                    # Keep outer physical tick capture but restore all experimental read hooks.
                    c._prepare_language_query=orig_p;c._language_token_distribution=orig_dist;c._episodic_mesh_context=orig_ep;c._language_tdr_context_scores=orig_tdr;c._language_score_context=orig_score;c._transmit_temporal_vector=orig_transfer;c._language_token_components=orig_components;life.hippo.language_evidence=orig_e
                    try:obs.append(public_observe(o,c,hf,text))
                    finally:
                        c._prepare_language_query=prep;c._language_token_distribution=dist;c._episodic_mesh_context=ep;c._language_tdr_context_scores=tdr;c._language_score_context=score;c._transmit_temporal_vector=transfer;life.hippo.language_evidence=evid
                        if arm=='head_gain':c._language_token_components=gain_variant(orig_components,lambda:phase['gain'])
                else:obs.append(observe(c,hf,text))
            if teacher:
                assert expected is not None and target is not None
                c.moe_cortex.release_fast_spike_adaptation()
                q,poles,_=c._prepare_language_query(src,c.compute_stimulus_vec64(c.encode_text(src)),fast=True,query_preparation_mode='consistent')
                q=c._decoder_query(q,poles);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.)
                for pos in range(len(expected)):c._language_token_distribution(q,expected[:pos],pos)
                r={}
            else:r=o.generate_response(src,max_tokens=max_tokens,query_preparation_mode='consistent',mesh_recovery_extra_windows=extra_windows)
            after=clock(c)
        finally:
            dh.retrieve_multiprobe=orig_d;h.modality_codes=orig_m;life.tick=orig_t;c._prepare_language_query=orig_p;life.hippo.language_evidence=orig_e
            c._language_token_distribution=orig_dist;c._episodic_mesh_context=orig_ep;c._language_tdr_context_scores=orig_tdr;c._language_score_context=orig_score
            c._transmit_temporal_vector=orig_transfer;c._language_token_components=orig_components
        assert after-t0==len(events)
    assert clock(c)==t0 and wt(h)==weights and dh.episode_slot_codes==codes and int(loop.total_updates)==s0 and sha(loop.w_projector)==wp
    for call in calls:
        if call['top_k']==5:
            event=next(e for e in events if e['tick']==call['tick']);assert event['recalled']==call['chosen']['top_episode_ids']
    return dict(arm=arm,source=src,history=obs,onset=phase['onset'],variant=variant,ticks=after-t0,events=events,calls=calls,distributions=distributions,expected=expected,lease_owner=phase['lease']['eid'] if phase['lease'] is not None else None,extra_windows=extra_windows,recovery=r.get('mesh_recovery',{}),decoder=r.get('selected_decoder_decision_token_ids',[]))

