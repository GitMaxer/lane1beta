"""Actual guarded vs native teaching-path alignment on a shared native checkpoint."""
import argparse,copy,json
from pathlib import Path
import torch
from sequence import run,train_pair,FIXTURE,HIST,free_sequence
from position_transfer import train_conditional
from trajectory_live import trajectory_query
from context_live import observe,ref_code,history_key
from scoped import ScopedLedger
from lease import make_lease,filter_native_retrieval,licensed_votes
from head import head_votes
from literal_ledger import row_fingerprint
from probe import clock,sha,wt,PIN
def aligned_train_pair(o,c,h,hf,idx,w,wave,i,updates,bank,guard):
    life=c.life;dh=h.vsa_dht;t0=clock(c);obs=[observe(c,hf,x['text']) for x in w['history']];onset=clock(c)+1;source=w['source'];code=ref_code(c,hf,source)
    orig_d=dh.retrieve_multiprobe;orig_m=h.modality_codes;orig_t=life.tick;orig_p=c._prepare_language_query;orig_e=life.hippo.language_evidence;orig_ep=c._episodic_mesh_context
    phase=dict(name='source',codes=None,lease=None,head={});calls=[];evidence=[]
    def mod(*a,**kw):
        r=orig_m(*a,**kw)
        if phase['name'] in ('source','decoder'):phase['codes']=tuple(tuple(v) for v in r)
        return r
    def retrieval(q,*args,**kw):
        n=orig_d(q,*args,**kw)
        if phase['codes']!=tuple(tuple(v) for v in q):return n
        top=kw.get('top_k',5)
        if phase['name']=='source':
            hk=history_key(obs,onset);hc=[x['source_code'] for x in obs[-2:]] if hk else None
            proposed=idx.rank(code,hc,k=top);eid,reason=idx.admit(h,source,obs,onset,[v[1] for v in proposed]);chosen=[] if eid is None else [eid]
            r=dict(n,top_episode_ids=chosen,top_scores=[v[0]/1.6 for v in proposed if v[1] in chosen],top_shard_hits=[0 for _ in chosen],inspected_records=len(idx.owners),speedup_vs_flat_scan=None) if guard else n
            if guard and top==5:phase['lease']=make_lease(h,eid,idx.version,idx.owners[eid]['fingerprint']) if eid is not None else None
            calls.append(dict(tick=h.tick_n,phase='source',native=n,chosen=r,reason=reason));return r
        if guard and phase['name']=='decoder' and top==5:
            r=filter_native_retrieval(n,phase['lease']['eid'] if phase['lease'] else None);calls.append(dict(tick=h.tick_n,phase='decoder',native=n,chosen=r));return r
        return n
    def tick(owner,x,*a,**kw):
        phase['codes']=None;return orig_t(owner,x,*a,**kw)
    def prep(*a,**kw):
        assert clock(c)+1==onset and history_key(obs,onset) is not None
        r=orig_p(*a,**kw);phase['name']='decoder';return r
    def evid(out,q,prefix,**kw):
        if kw.get('return_diagnostics'):
            raw=orig_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True));v=licensed_votes(h,phase['lease'],list(prefix),*raw) if guard else raw
            head,ancestry=head_votes(h,list(prefix),v[0],v[2]);phase['head']=head
            evidence.append(dict(prefix=list(prefix),native=raw[1],status=v[1],raw_votes=raw[0],votes=v[0],head=head,owners=ancestry));return v
        return orig_e(out,q,prefix,**kw)
    def ep(q,votes):
        if not guard:return orig_ep(q,votes)
        mul=float(getattr(c,'_last_pool_c_meta',{}).get('novelty_da_multiplier',1.))
        # Mix current positive prefix-specific native head and permitted native horizon.
        head={t:s*mul for t,s in phase['head'].items()};assert all(t in votes and s<=votes[t]+1e-7 for t,s in head.items())
        hv,meta=orig_ep(q,head);vv,m=orig_ep(q,votes)
        if float(hv.norm())>0 and float(vv.norm())>0:return torch.nn.functional.normalize(hv+.5*vv,dim=0),dict(meta,training_trajectory_mix=True)
        return (hv,meta) if float(hv.norm())>0 else (vv,m)
    dh.retrieve_multiprobe=retrieval;h.modality_codes=mod;life.tick=tick;c._prepare_language_query=prep;life.hippo.language_evidence=evid;c._episodic_mesh_context=ep
    try:
        # Exact response is the observed actual trainer label, never supplied to
        # retrieval. Decode existing owner BPE and preserve full content key.
        target=c.decode_tokens(w['response'][:-1]);assert c.encode_text(target)==w['response'][:-1]
        r=train_pair(o,c,h,c.spiking_language_loop,source,target,'wave16-align-'+str(i),'bank_span',wave,i,updates,bank)
    finally:
        dh.retrieve_multiprobe=orig_d;h.modality_codes=orig_m;life.tick=orig_t;c._prepare_language_query=orig_p;life.hippo.language_evidence=orig_e;c._episodic_mesh_context=orig_ep
    assert r['accepted']==0 and row_fingerprint(h.episodes[next(i for i,ep in enumerate(h.episodes) if ep[5]['dht_episode_id']==w['eid'])])==w['fingerprint']
    r.update(history=obs,physical_ticks=clock(c)-t0,calls=calls,evidence=evidence,target_owner=w['eid'],guard=guard)
    return r
def evaluate(a):
    seed=182;a.waves=12;a.prefix_role=False
    o,c,base=run(a,seed,'bank_span',return_core=True);assert base['accepted'];h=c.life.hippo.episodic;hf=copy.deepcopy(h)
    owners,data,positions,train0=train_conditional(o,c,h,hf,seed,base,False);known=[x for x in data if x['kind']=='known']
    start=clock(c);start_sll=int(c.spiking_language_loop.total_updates);start_w=sha(c.spiking_language_loop.w_projector);start_h=wt(h)
    snapshot=c.export_runtime_state();groups=[]
    for arm in ('stock_teaching','guard_teaching'):
        if arm!='stock_teaching':
            c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
            h=c.life.hippo.episodic
            assert clock(c)==start and int(c.spiking_language_loop.total_updates)==start_sll and sha(c.spiking_language_loop.w_projector)==start_w and wt(h)==start_h
        idx=ScopedLedger(h,c._id_to_token_raw,owners);records=[];updates=[];bank={}
        for epoch in range(2):
            for i in ((0,1,2,3) if epoch==0 else (3,2,1,0)):
                records.append(aligned_train_pair(o,c,h,hf,idx,known[i],epoch+200,i,updates,bank,arm=='guard_teaching'))
        training_ticks=clock(c)-start;ss=int(c.spiking_language_loop.total_updates)-start_sll
        # New local SLL weights, same actual owner namespace; test stock/guard/lease (not new position reference).
        idx=ScopedLedger(h,c._id_to_token_raw,owners);controls=[free_sequence(o,c,*FIXTURE[seed][i],[]) for i in (0,1)]
        plan=[]
        for w in known:
            expected=w['response'];opp=c.encode_text(FIXTURE[seed][1-w['order']][1])[0];hist=[x['text'] for x in w['history']]
            plan.extend([(w['source'],hist,w['eid'],expected,opp,'exact'),(w['source'],['unrelated daylight observation',*hist],w['eid'],expected,opp,'leading')])
        plan.append(('shared conditional source',['unrelated daylight observation','unseen purple mountain'],None,None,None,'ambiguous'))
        qs=[]
        for j,(src,hist,eid,expected,opp,kind) in enumerate(plan):
            rows=[trajectory_query(o,c,h,hf,idx,src,hist,k,kind,expected[0] if expected else None,opp,max_tokens=len(expected) if expected else 3,expected=expected) for k in (('stock','guard','lease','lease_mix') if getattr(a,'mix_eval',False) else ('stock','guard','lease'))]
            for x in rows:x.update(i=j,target_owner=eid,kind='known' if expected else 'negative')
            qs.extend(rows)
        groups.append(dict(arm=arm,training_ticks=training_ticks,sll=ss,projector_sha=sha(c.spiking_language_loop.w_projector),training=records,updates=updates,controls=controls,queries=qs,physical_ticks=training_ticks+sum(x['ticks'] for x in controls+qs),public_calls=len(controls)+len(qs)))
        print(arm,'controls',sum(x['correct'] for x in controls),'role',[(k,sum(x['decoder']==x['expected'] for x in qs if x['arm']==k and x['expected'] is not None)) for k in (('stock','guard','lease','lease_mix') if getattr(a,'mix_eval',False) else ('stock','guard','lease'))],flush=True)
    return dict(seed=seed,control=base,initial_training=train0,groups=groups,training_ticks=base['training_ticks']+train0['ticks']+sum(x['training_ticks'] for x in groups),physical_ticks=base['physical_ticks']+train0['ticks']+sum(x['physical_ticks'] for x in groups),
                sll=base['sll']+sum(x['sll'] for x in groups),verified_owners=len(owners),public_calls=base['public_calls']+sum(x['public_calls'] for x in groups),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--mix-eval',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a);(a.dir/('alignment_mix.json' if a.mix_eval else 'alignment.json')).write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
