"""Actual public conversational histories, interval verified to native trainer owner."""
from context_live import *
from event_receipt import event_key,hash_event,EventLedger,valid_event

def public_observe(o,c,hf,txt):
    # Actual public call, no reset, no extra learning; preserve physiological history.
    life=c.life;h=life.hippo.episodic
    old=[(c,'learning_enabled'),(life,'learning_enabled'),(c.spiking_language_loop,'learning_enabled'),(c,'online_learning_enabled'),(c,'dialogue_writes_enabled'),(c,'external_online_learning_allowed')]
    previous=[getattr(x,k) for x,k in old]
    for x,k in old:setattr(x,k,False)
    t0=clock(c);s0=int(c.spiking_language_loop.total_updates);n0=len(h.episodes);weights=wt(h)
    orig_tick=life.tick;orig_p=c._prepare_language_query;frames=[];phase={'name':'decoder','prep':0}
    def tick(owner,x,*a,**kw):
        t=clock(c);out=orig_tick(owner,x,*a,**kw);assert clock(c)==t+1 and torch.equal(life.action_context,x)
        p=life._last_hippo.hippo
        role=phase['name']
        if role=='prep':
            role='source' if phase['prep']==0 else 'motor';phase['prep']+=1
        frames.append(dict(tick=clock(c),role=role,input_sha=sha(x),ec=sha(p.ec),dg=sha(p.dg),ca3=sha(p.ca3),context=sha(h._context_ema)))
        return out
    def prep(prompt,*a,**kw):
        assert prompt==txt and phase['prep']==0
        phase['name']='prep';out=orig_p(prompt,*a,**kw);phase['name']='decoder';return out
    life.tick=tick;c._prepare_language_query=prep
    try:r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent')
    finally:
        life.tick=orig_tick;c._prepare_language_query=orig_p
        for (x,k),value in zip(old,previous):setattr(x,k,value)
    assert len(frames)==clock(c)-t0 and phase['prep']==2
    assert wt(h)==weights and len(h.episodes)==n0 and int(c.spiking_language_loop.total_updates)==s0
    e=dict(text=txt,ids=exact(' '+txt),start=t0+1,end=clock(c),frames=frames,source_code=ref_code(c,hf,txt),decoder_executed=bool(r.get('main_beam_entered') and r.get('selected_decoder_decision_token_ids')))
    e['seal']=hash_event(e)
    assert valid_event(e,c._id_to_token_raw),(txt,r.keys(),e)
    return e

def train_events(a,seed,fixture):
    o,c,h,hf=setup(a,seed);geom=geometry(hf);owners={};data=[];tasks=[]
    boot=o.train_wave_with_neuromodulator_reward([TokenizedDialogPair('wave14-boot',c.encode_text('neutral reference'),c.encode_text('ready'))],1,training_modules='spiking',query_preparation_mode='consistent')
    assert len(h.episodes)==0 and int(c.spiking_language_loop.total_updates)>0
    print('bootstrap',seed,clock(c),int(c.spiking_language_loop.total_updates),flush=True)
    for i,(src,A,B) in enumerate(fixture):
        hs=[(A,B),(B,A)];order=[0,1] if (seed+i)%2 else [1,0]
        tasks.extend((src,hs[j],('first','second')[j],i,j,'known') for j in order)
    tasks.extend((('shared conditional source',(DUMMY,NOVEL),ans,-1,j,'ambiguous') for j,ans in enumerate(('ready','done'))))
    for txt,history,response,family,order,kind in tasks:
        t0=clock(c);s0=int(c.spiking_language_loop.total_updates);n0=len(h.episodes)
        obs=[public_observe(o,c,hf,x) for x in history];pre=values(h._context_ema);onset=clock(c)+1
        orig=c._prepare_language_query;seen=[]
        def prep(*args,**kwargs):
            assert clock(c)+1==onset and event_key(obs,onset,c._id_to_token_raw)==history
            ret=orig(*args,**kwargs);p=c.life._last_hippo.hippo
            seen.append(dict(onset=onset,terminal=clock(c),ec=sha(p.ec),dg=sha(p.dg),ca3=sha(p.ca3),context=sha(h._context_ema)));return ret
        c._prepare_language_query=prep
        ids=exact(' '+txt);pair=TokenizedDialogPair('wave14-public-event-'+str(len(data)),ids,c.encode_text(response))
        try:res=o.train_wave_with_neuromodulator_reward([pair],len(data)+1,training_modules='joint',query_preparation_mode='consistent')
        finally:c._prepare_language_query=orig
        st=res['pair_training_statuses'][0];assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n0+1 and len(seen)==1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*ids,-1,*pair.response_ids,c.eos_token_id]))
        assert [sha(x) for x in (*ep[:3],ep[5]['query_context'])]==[seen[0][m] for m in ('ec','dg','ca3','context')]
        w=dict(eid=eid,source=txt,history=obs,onset=onset,source_code=ref_code(c,hf,txt),history_codes=[r['source_code'] for r in obs],
               fingerprint=row_fingerprint(ep),prior=pre,post=values(ep[5]['query_context']),native_address=seen[0],response=response,family=family,order=order,
               kind=kind,training_status=st['training_status'],before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0)
        owners[eid]=w;data.append(w);print('public trained',seed,len(data),clock(c),flush=True)
    assert geometry(hf)==geom
    return o,c,h,hf,owners,data

def case_event(o,c,h,hf,owners,ledger,txt,history,state,arm,variant='exact'):
    life=c.life;dht=h.vsa_dht;t0=clock(c);w=wt(h);sll=int(c.spiking_language_loop.total_updates);codes=copy.deepcopy(dht.episode_slot_codes)
    orig_tick=life.tick;orig_p=c._prepare_language_query;orig_m=h.modality_codes;orig_d=dht.retrieve_multiprobe;orig_b=life.modulator_bundle;orig_e=life.hippo.language_evidence
    evidence=[];events=[];calls=[];obs=[];bundles=[];phase={'name':'warm','codes':None,'onset':None,'prior':None}
    src=ref_code(c,hf,txt)
    def mod(owner,bundle=None):
        out=orig_b(owner,bundle)
        if bundle is not None:bundles.append(dict(tick=int(c.chemistry.tick),ach=float(out['ach']),ne=float(out['ne']),da=float(out['da'])))
        return out
    def evidence_hook(out,q,prefix,**kwargs):
        if kwargs.get('return_diagnostics'):
            result=orig_e(out,q,prefix,**dict(kwargs,capture_vote_ancestry=True))
            votes,status,d=result
            evidence.append(dict(phase=phase['name'],tick=clock(c),prefix=list(prefix),votes=votes,status=status,diagnostics=d,
                                 query=sha(q),prediction=sha(out.predicted_next) if out is not None and out.predicted_next is not None else None))
            return result
        return orig_e(out,q,prefix,**kwargs)
    def modality(*args,**kwargs):
        out=orig_m(*args,**kwargs)
        if phase['name']=='source':phase['codes']=tuple(tuple(v) for v in out)
        return out
    def retrieval(q,*args,**kwargs):
        native=orig_d(q,*args,**kwargs);k=tuple(tuple(v) for v in q)
        if phase['name']!='source' or phase['codes']!=k:return native
        topk=kwargs.get('top_k',5);hk=event_key(obs,phase['onset'],c._id_to_token_raw)
        hc=[v['source_code'] for v in obs[-2:]] if hk else None
        m=chemistry_weight(max(0.,min(1.,bundles[-1]['ach'])))
        source_rank=rank(owners,src,hc,0.,topk)
        late_rank=rank(owners,src,hc,.60,topk,[z[1] for z in source_rank])
        fixed_rank=rank(owners,src,hc,.60,topk);chem_rank=rank(owners,src,hc,m,topk)
        pre_rank=sorted(((cos(phase['prior'],x['prior']),eid) for eid,x in owners.items()),key=lambda z:(-z[0],z[1]))[:topk]
        post_rank=sorted(((cos(values(h._context_ema),x['post']),eid) for eid,x in owners.items()),key=lambda z:(-z[0],z[1]))[:topk]
        ranks=dict(source=source_rank,late=late_rank,fixed=fixed_rank,chem=chem_rank,pre=pre_rank,post=post_rank)
        admissions={name:ledger.admit(h,txt,obs,phase['onset'],[v[1] for v in rr]) for name,rr in ranks.items()}
        selected=chem_rank if arm=='chem' else fixed_rank
        valid,reason=admissions['chem' if arm=='chem' else 'fixed']
        if arm=='stock':chosen=native
        else:
            ids=[valid] if valid is not None else []
            # Deliberately separate normalized experimental score; no native shard hit is manufactured.
            chosen=dict(native,top_episode_ids=ids,top_scores=[x[0]/(1+(m if arm=='chem' else .60)) for x in selected if x[1] in ids],
                        top_shard_hits=[0 for _ in ids],inspected_records=len(owners),speedup_vs_flat_scan=None)
        calls.append(dict(tick=h.tick_n,top_k=topk,native=native,ranks=ranks,admissions=admissions,chosen=chosen,m=m,bundle=bundles[-1],history=hk))
        return chosen
    def tick(owner,x,*args,**kwargs):
        phase['codes']=None;before=clock(c);nb=len(bundles);out=orig_tick(owner,x,*args,**kwargs);after=clock(c)
        assert before+1==after and len(bundles)==nb+1 and torch.equal(life.action_context,x)
        p=life._last_hippo
        events.append(dict(tick=after,phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),
                           context=sha(h._context_ema),recalled=list(p.recalled_episode_ids),concepts=list(p.concept_chain),theta=dict(p.theta),
                           retained=copy.deepcopy(life.hippo._language_recall),chem=bundles[-1]))
        return out
    def prep(*args,**kwargs):
        phase.update(name='source',onset=clock(c)+1,prior=values(h._context_ema));out=orig_p(*args,**kwargs);phase['name']='motor';return out
    with c.evaluation_context():
        life.tick=tick;c._prepare_language_query=prep;h.modality_codes=modality;dht.retrieve_multiprobe=retrieval;life.modulator_bundle=mod;life.hippo.language_evidence=evidence_hook
        try:
            # Align natural theta to the same phase at source onset without editing theta.
            pad=(4-int(life.hippo.theta._token_index%8)-3*len(history)-(variant=='gap'))%8
            for _ in range(pad):observe(c,hf,DUMMY)
            for i,text in enumerate(history):
                if variant=='gap' and i==1:observe(c,hf,DUMMY)
                c._prepare_language_query=orig_p
                try: obs.append(public_observe(o,c,hf,text))
                finally:c._prepare_language_query=prep
            if STATES[state] is not None:
                c.chemistry.s.ach,c.chemistry.s.ne,c.chemistry.s.da=STATES[state];c.chemistry._validate_live_scalar_state()
            r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent');after=clock(c)
        finally:life.tick=orig_tick;c._prepare_language_query=orig_p;h.modality_codes=orig_m;dht.retrieve_multiprobe=orig_d;life.modulator_bundle=orig_b;life.hippo.language_evidence=orig_e
        assert after-t0==len(events)
    assert clock(c)==t0 and wt(h)==w and dht.episode_slot_codes==codes and int(c.spiking_language_loop.total_updates)==sll
    for call in calls:
        if call['top_k']==5:
            event=next(e for e in events if e['tick']==call['tick'])
            assert event['recalled']==call['chosen']['top_episode_ids']
    return dict(source=txt,history=history,receipt_history=event_key(obs,phase['onset'],c._id_to_token_raw),obs=obs,onset=phase['onset'],state=state,arm=arm,variant=variant,ticks=after-t0,events=events,calls=calls,evidence=evidence,decoder=r.get('selected_decoder_decision_token_ids',[]))
def run_events(a,seed,fixture):
    o,c,h,hf,owners,data=train_events(a,seed,fixture);ledger=EventLedger(h,c._id_to_token_raw,owners)
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    queries=[]
    for x in data:
        if x['kind']!='known':continue
        hs=[v['text'] for v in x['history']]
        for state in ('natural','low','high'):queries.append((x['source'],hs,state,'exact',x['eid']))
        if x['order']==0:
            queries.extend([(x['source'],[DUMMY,*hs],'natural','leading',x['eid']),
                            (x['source'],hs[-1:],'natural','missing',None),
                            (x['source'],hs,'natural','gap',None),
                            (x['source'],[NOVEL,hs[-1]],'natural','unknown_history',None)])
    queries.extend([('shared conditional source',[DUMMY,NOVEL],'natural','ambiguous',None),('unknown source',[DUMMY,NOVEL],'natural','unknown_source',None)])
    rows=[]
    for i,(txt,hist,state,variant,target) in enumerate(queries):
        for arm in ('stock','fixed','chem'):
            r=case_event(o,c,h,hf,owners,ledger,txt,hist,state,arm,variant);r.update(i=i,target=target,seed=seed);rows.append(r)
        l=rows[-3]
        for r in rows[-2:]:
            lp=[e for e in l['events'] if e['phase']=='source'];rp=[e for e in r['events'] if e['phase']=='source']
            assert len(lp)==len(rp)==2
            assert all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','chem')) for x,y in zip(lp,rp))
        print('public query',seed,i,len(queries),state,variant,flush=True)
    return dict(seed=seed,scale=False,event_mode=True,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in rows),sll=sll,owners=data,queries=rows,
                public_calls=len(data)*2+sum(1+len(r['history']) for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run_events(a,a.seed,BASE[:2] if a.seed==168 else HELD[-2:]);(a.dir/f'event_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
