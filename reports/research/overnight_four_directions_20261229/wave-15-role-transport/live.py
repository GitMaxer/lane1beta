"""Actual native joint or hippocampal-only ownership, native public role evidence transport."""
import argparse,copy,inspect,json,math,textwrap,types
from pathlib import Path
import torch
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256
from control import controls,WORDS,PROMPTS,vals
from control_fit import fit,free
from context_live import observe,ref_code,exact,history_key,STATES,geometry
from probe import clock,sha,wt,PIN
from literal_ledger import row_fingerprint
from scoped import ScopedLedger
from head import head_votes
from event_live import public_observe
from event_receipt import event_key

FIXTURES={
 175:[('resolve actor','the teacher follows the pupil','the pupil follows the teacher'),('resolve destination','the pilot visits the doctor','the doctor visits the pilot'),('resolve authority','the nurse helps the sailor','the sailor helps the nurse')],
 176:[('identify carrier','the farmer meets the dancer','the dancer meets the farmer'),('identify recipient','the painter sees the captain','the captain sees the painter'),('identify controller','the chef calls the judge','the judge calls the chef')],
 177:[('resolve actor','the teacher follows the pupil','the pupil follows the teacher'),('resolve destination','the pilot visits the doctor','the doctor visits the pilot'),('resolve authority','the nurse helps the sailor','the sailor helps the nurse')],
 178:[('identify carrier','the farmer meets the dancer','the dancer meets the farmer'),('identify recipient','the painter sees the captain','the captain sees the painter'),('identify controller','the chef calls the judge','the judge calls the chef')],
 179:[('identify witness','the actor sees the driver','the driver sees the actor'),('identify recipient','the baker helps the diver','the diver helps the baker')],
 180:[('locate witness','the engineer follows the miner','the miner follows the engineer'),('locate receiver','the librarian greets the runner','the runner greets the librarian')]
}
DUMMY='unrelated daylight observation'
NOVEL='unseen purple mountain'
ARMS=('stock','guard','memory_off','head','head_disjoint','head_gain')
def train_context(o,c,h,hf,seed,scope,ctrl,event_mode=False):
    owners={};data=[];words=WORDS[seed];geom=geometry(hf)
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source=next(x['source'] for x in ctrl['owners'] if x['eid']==eid)
        assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    tasks=[]
    for fam,(src,A,B) in enumerate(FIXTURES[seed]):
        for j in ((0,1) if (seed+fam)%2 else (1,0)):
            tasks.append((src,(A,B) if j==0 else (B,A),words[j],fam,j,'known'))
    tasks.extend((('shared conditional source',(DUMMY,NOVEL),word,-1,j,'ambiguous') for j,word in enumerate(words)))
    tstart=clock(c);sstart=int(c.spiking_language_loop.total_updates)
    for i,(src,hist,response,fam,j,kind) in enumerate(tasks):
        t0=clock(c);s0=int(c.spiking_language_loop.total_updates);n0=len(h.episodes)
        obs=[(public_observe(o,c,hf,text) if event_mode else observe(c,hf,text)) for text in hist];onset=clock(c)+1;old=c._prepare_language_query;seen=[]
        def prep(*args,**kw):
            assert clock(c)+1==onset and (event_key(obs,onset,c._id_to_token_raw) if event_mode else history_key(obs,onset))==hist
            r=old(*args,**kw);p=c.life._last_hippo.hippo
            seen.append(dict(onset=onset,terminal=clock(c),ec=sha(p.ec),dg=sha(p.dg),ca3=sha(p.ca3),context=sha(h._context_ema)));return r
        c._prepare_language_query=prep
        p=TokenizedDialogPair('wave15-conditional-'+str(i),exact(' '+src),c.encode_text(response));assert len(p.response_ids)==1
        try:r=o.train_wave_with_neuromodulator_reward([p],100+i,training_modules=scope,query_preparation_mode='consistent')
        finally:c._prepare_language_query=old
        st=r['pair_training_statuses'][0];assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n0+1 and len(seen)==1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*p.stimulus_ids,-1,*p.response_ids,c.eos_token_id]))
        assert [sha(x) for x in (*ep[:3],ep[5]['query_context'])]==[seen[0][m] for m in ('ec','dg','ca3','context')]
        owner=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=obs,history_codes=[r['source_code'] for r in obs],onset=onset,
                   fingerprint=row_fingerprint(ep),response_id=p.response_ids[0],response=response,family=fam,order=j,kind=kind,native_address=seen[0],
                   before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0,status=st['training_status'])
        owners[eid]=owner;data.append(owner)
        print('conditional train',seed,i,scope,clock(c),flush=True)
    assert geometry(hf)==geom
    if scope=='hippocampus':assert int(c.spiking_language_loop.total_updates)==sstart
    return owners,data,dict(ticks=clock(c)-tstart,sll=int(c.spiking_language_loop.total_updates)-sstart)

def gain_variant(original,gain_cb):
    # Compile only the pinned native function with a single bounded gain at
    # already-normalized episodic input. No file edits or output-logit changes.
    f=original.__func__;src=textwrap.dedent(inspect.getsource(f));needle='F.normalize(vector.to(q_vec), p=2, dim=0) for vector in mesh_base_inputs'
    assert src.count(needle)==1
    changed=src.replace(needle,'F.normalize(vector.to(q_vec), p=2, dim=0) * (wave15_gain() if vector is episodic_context else 1.0) for vector in mesh_base_inputs')
    ns=dict(f.__globals__,wave15_gain=gain_cb);exec(compile(changed,'<wave15-pre-mesh-gain>','exec'),ns)
    return types.MethodType(ns[f.__name__],original.__self__)

def query(o,c,h,hf,idx,src,hist,arm,variant,target=None,opposite=None,teacher=False,unconditional=False,max_tokens=1):
    life=c.life;dh=h.vsa_dht;loop=c.spiking_language_loop;t0=clock(c);s0=int(loop.total_updates);weights=wt(h);wp=sha(loop.w_projector);codes=copy.deepcopy(dh.episode_slot_codes)
    orig_d=dh.retrieve_multiprobe;orig_m=h.modality_codes;orig_t=life.tick;orig_p=c._prepare_language_query;orig_e=life.hippo.language_evidence
    orig_dist=c._language_token_distribution;orig_ep=c._episodic_mesh_context;orig_tdr=c._language_tdr_context_scores;orig_score=c._language_score_context
    orig_transfer=c._transmit_temporal_vector;orig_components=c._language_token_components
    phase={'name':'warm','codes':None,'onset':None,'distribution':False,'head':{},'ancestry':{},'gain':1.,'cue_role':None}
    events=[];calls=[];obs=[];ev=[];distributions=[];trans=[];contexts=[];tdrs=[];cue=[];source=ref_code(c,hf,src)
    def mod(*a,**kw):
        r=orig_m(*a,**kw)
        if phase['name']=='source':phase['codes']=tuple(tuple(v) for v in r)
        return r
    def retrieval(q,*a,**kw):
        native=orig_d(q,*a,**kw)
        if phase['name']!='source' or phase['codes']!=tuple(tuple(v) for v in q):return native
        top=kw.get('top_k',5);hk=idx.key(obs,phase['onset']);hc=[x['source_code'] for x in obs[-2:]] if hk else None
        proposed=idx.rank(source,hc,k=top);owner,reason=idx.admit(h,src,obs,phase['onset'],[v[1] for v in proposed],unconditional=unconditional)
        selected=[] if owner is None else [owner];result=native if arm=='stock' else dict(native,top_episode_ids=selected,top_scores=[x[0]/1.6 for x in proposed if x[1] in selected],top_shard_hits=[0 for _ in selected],inspected_records=len(idx.owners),speedup_vs_flat_scan=None)
        calls.append(dict(tick=h.tick_n,top_k=top,native=native,proposed=proposed,chosen=result,reason=reason));return result
    def tick(owner,x,*a,**kw):
        phase['codes']=None;t=clock(c);r=orig_t(owner,x,*a,**kw);after=clock(c);assert after==t+1 and torch.equal(life.action_context,x);p=life._last_hippo
        z=r.zone_event_frames[0]
        events.append(dict(tick=after,phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),context=sha(h._context_ema),
                           recalled=list(p.recalled_episode_ids),retained=copy.deepcopy(life.hippo._language_recall),mesh=sha(z.mesh_activity),spikes=float(z.spikes.sum()) if hasattr(z,'spikes') else None));return r
    def prep(*a,**kw):
        phase.update(name='source',onset=clock(c)+1);r=orig_p(*a,**kw);phase['name']='decoder';return r
    def evid(out,q,prefix,**kw):
        if kw.get('return_diagnostics'):
            v=orig_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True));head,ancestry=head_votes(h,list(prefix),v[0],v[2]);phase.update(head=head,ancestry=ancestry)
            ev.append(dict(tick=clock(c),prefix=list(prefix),status=v[1],votes=v[0],head=head,head_ancestry=ancestry,diagnostics=v[2]));return v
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
            elif arm in ('head','head_disjoint','head_gain'):
                mul=float(getattr(c,'_last_pool_c_meta',{}).get('novelty_da_multiplier',1.))
                passed={token:float(v)*mul for token,v in phase['head'].items()}
                assert all(t in votes and s<=votes[t]+1e-7 for t,s in passed.items())
                phase['gain']=.5+1.5*max(0.,min(1.,max(phase['head'].values(),default=0.)))
                v,meta=orig_ep(q,passed)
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
        track=[target,opposite,c.eos_token_id] if target is not None else [c.eos_token_id]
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
            ix=ids.index(target);io=ids.index(opposite);ie=ids.index(c.eos_token_id)
            rr.update(target=target,opposite=opposite,target_score=float(lg[ix]),opposite_score=float(lg[io]),eos_score=float(lg[ie]),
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
                assert target is not None
                q,poles,_=c._prepare_language_query(src,c.compute_stimulus_vec64(c.encode_text(src)),fast=True,query_preparation_mode='consistent')
                q=c._decoder_query(q,poles)
                c._language_token_distribution(q,[],0)
                c._language_token_distribution(q,[target],1)
                r={}
            else:r=o.generate_response(src,max_tokens=max_tokens,query_preparation_mode='consistent')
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
    return dict(arm=arm,source=src,history=obs,onset=phase['onset'],variant=variant,ticks=after-t0,events=events,calls=calls,distributions=distributions,decoder=r.get('selected_decoder_decision_token_ids',[]))

def run(a,seed,scope):
    o,c,ctrl=controls(a,seed);h=c.life.hippo.episodic
    calibrated=fit(o,c,seed)
    head_calibration=None
    if a.head_cal:
        from head_cal import calibrate_head
        head_calibration=calibrate_head(o,c,h,copy.deepcopy(h),seed,ctrl,calibrated,query)
    wp_before=sha(c.spiking_language_loop.w_projector)
    hf=copy.deepcopy(h);owners,data,train=train_context(o,c,h,hf,seed,scope,ctrl,a.event_mode);idx=ScopedLedger(h,c._id_to_token_raw,owners,a.event_mode)
    wp_after=sha(c.spiking_language_loop.w_projector);train.update(projector_before=wp_before,projector_after=wp_after)
    if scope=='hippocampus':assert wp_before==wp_after
    # Native prior unambiguous production recheck at identical final checkpoint.
    post_controls=[free(o,c,PROMPTS[seed][i],WORDS[seed][i],[]) for i in (0,1)]
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    queries=[];words=[c.encode_text(w)[0] for w in WORDS[seed]];plan=[]
    for w in data:
        if w['kind']=='known':
            hs=[r['text'] for r in w['history']];target=w['response_id'];opp=words[1-words.index(target)]
            plan.append((w['source'],hs,'exact',w['eid'],target,opp))
            if w['order']==0:
                plan.append((w['source'],[DUMMY,*hs],'leading',w['eid'],target,opp))
                plan.append((w['source'],[NOVEL,hs[-1]],'unknown_history',None,None,None))
    plan.extend([('shared conditional source',[DUMMY,NOVEL],'ambiguous',None,None,None),('unknown source',[DUMMY,NOVEL],'unknown_source',None,None,None),
                 (data[0]['source'],[r['text'] for r in data[0]['history']],'gap',None,None,None)])
    for i,(src,hist,variant,owner,target,opposite) in enumerate(plan):
        rows=[query(o,c,h,hf,idx,src,hist,arm,variant,target,opposite) for arm in ARMS]
        for r in rows:r.update(seed=seed,i=i,target_owner=owner,target=target,opposite=opposite)
        g0=[x for x in rows[0]['events'] if x['phase']=='source']
        for r in rows[1:]:
            g=[x for x in r['events'] if x['phase']=='source'];assert len(g0)==len(g)==2
            assert all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(g0,g))
        queries.extend(rows);print('live',seed,i,len(plan),variant,flush=True)
    return dict(seed=seed,scope=scope,event_mode=a.event_mode,control=ctrl,calibration=calibrated,head_calibration=head_calibration,post_controls=post_controls,owners=data,training=train,
                training_ticks=clock(c),physical_ticks=clock(c)+(ctrl['physical_ticks']-ctrl['training_ticks'])+calibrated['physical_ticks']+sum(x['ticks'] for x in post_controls+queries)+(head_calibration['physical_ticks'] if head_calibration else 0),
                sll=int(c.spiking_language_loop.total_updates),verified_owners=len(owners),public_calls=sum(len(x['rows']) for x in ctrl['measurements'])+calibrated['public_calls']+len(post_controls)+len(queries)+(head_calibration['public_calls'] if head_calibration else 0)+(2*len(data)+sum(len(q['history']) for q in queries) if a.event_mode else 0),queries=queries)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--scope',choices=['hippocampus','joint'],default='hippocampus');p.add_argument('--event-mode',action='store_true');p.add_argument('--head-cal',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,a.seed,a.scope);(a.dir/f'live_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
