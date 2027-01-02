"""Actual live memory after observed duplicate occurrences, before/after conflict."""
import argparse,copy,json
from pathlib import Path
import torch
from context_live import setup,observe,ref_code,BASE,DUMMY,NOVEL,exact
from witness import seal,validated
from occurrence import OccurrenceIndex
from literal_ledger import row_fingerprint
from probe import clock,sha,wt,PIN
from ziwago.app.data import TokenizedDialogPair

def attempt(o,c,h,hf,j,src,hist,response):
    t0=clock(c);n0=len(h.episodes);s0=int(c.spiking_language_loop.total_updates);obs=[seal(observe(c,hf,t)) for t in hist];onset=clock(c)+1
    original=h.store_episode;seen=[];ids=exact(' '+src);rids=c.encode_text(response);key=':'.join(map(str,[*ids,-1,*rids,c.eos_token_id]))
    old=[(i,ep) for i,ep in enumerate(h.episodes) if ep[5]['key']==key];assert len(old)<=1
    fp=row_fingerprint(old[0][1]) if old else None;dht0=copy.deepcopy(h.vsa_dht.episode_slot_codes)
    def store(*args,**kwargs):
        p=kwargs['language_payload'];assert p['key']==key and list(p['target_ids'])==[*rids,c.eos_token_id]
        t=clock(c);r=original(*args,**kwargs);seen.append(dict(tick=t,accepted=bool(r),key=key,context_sha=sha(kwargs['context']),query_sha=sha(p['query'])));return r
    h.store_episode=store
    try:result=o.train_wave_with_neuromodulator_reward([TokenizedDialogPair('wave14-live-occ-'+str(j),ids,rids)],j+1,training_modules='joint',query_preparation_mode='consistent')
    finally:h.store_episode=original
    s=result['pair_training_statuses'][0];assert len(seen)==1 and seen[0]['accepted']==bool(s['module_updates']['hippocampus'])
    if seen[0]['accepted']:
        assert len(h.episodes)==n0+1 and not old;i=n0;ep=h.episodes[i];classification='accepted'
    else:
        assert len(old)==1 and len(h.episodes)==n0 and h.vsa_dht.episode_slot_codes==dht0;i,ep=old[0];assert row_fingerprint(ep)==fp;classification='exact_duplicate_refused'
    eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(i,ep,eid)])[i]
    return dict(source=src,source_code=ref_code(c,hf,src),history=obs,history_codes=[r['source_code'] for r in obs],onset=onset,eid=eid,key=key,
                fingerprint=row_fingerprint(ep),classification=classification,terminal_store_observed=True,store=seen[0],training_status=s['training_status'],before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0)

def query(o,c,h,hf,idx,src,hist,arm,gap=False):
    life=c.life;dh=h.vsa_dht;t0=clock(c);s0=int(c.spiking_language_loop.total_updates);weights=wt(h);codes=copy.deepcopy(dh.episode_slot_codes)
    orig_d=dh.retrieve_multiprobe;orig_m=h.modality_codes;orig_t=life.tick;orig_p=c._prepare_language_query;orig_e=life.hippo.language_evidence
    phase={'name':'warm','codes':None,'onset':None};rows=[];events=[];calls=[];evidence=[];code=ref_code(c,hf,src)
    def mod(*a,**kw):
        r=orig_m(*a,**kw)
        if phase['name']=='source':phase['codes']=tuple(tuple(v) for v in r)
        return r
    def retrieval(q,*a,**kw):
        native=orig_d(q,*a,**kw)
        if phase['name']!='source' or phase['codes']!=tuple(tuple(v) for v in q):return native
        top=kw.get('top_k',5);context=validated(rows,phase['onset'],c._id_to_token_raw)
        hc=[x['source_code'] for x in rows[-2:]] if context else None
        proposed=idx.rank(code,hc,k=top);chosen_owner,reason=idx.admit(h,src,rows,phase['onset'],[v[1] for v in proposed])
        selected=[] if chosen_owner is None else [chosen_owner]
        chosen=native if arm=='stock' else dict(native,top_episode_ids=selected,top_scores=[x[0]/1.6 for x in proposed if x[1] in selected],top_shard_hits=[0 for _ in selected],inspected_records=len(idx.owners),speedup_vs_flat_scan=None)
        calls.append(dict(tick=h.tick_n,top_k=top,native=native,proposed=proposed,chosen=chosen,reason=reason));return chosen
    def tick(owner,x,*a,**kw):
        phase['codes']=None;t=clock(c);r=orig_t(owner,x,*a,**kw);assert clock(c)==t+1 and torch.equal(life.action_context,x);p=life._last_hippo
        events.append(dict(tick=clock(c),phase=phase['name'],input=sha(x),ec=sha(p.hippo.ec),dg=sha(p.hippo.dg),ca3=sha(p.hippo.ca3),context=sha(h._context_ema),
                           recalled=list(p.recalled_episode_ids),retained=copy.deepcopy(life.hippo._language_recall)));return r
    def prep(*a,**kw):
        phase.update(name='source',onset=clock(c)+1);r=orig_p(*a,**kw);phase['name']='decoder';return r
    def evid(out,q,prefix,**kw):
        if kw.get('return_diagnostics'):
            v=orig_e(out,q,prefix,**dict(kw,capture_vote_ancestry=True));evidence.append(dict(status=v[1],votes=v[0],diagnostics=v[2]));return v
        return orig_e(out,q,prefix,**kw)
    with c.evaluation_context():
        dh.retrieve_multiprobe=retrieval;h.modality_codes=mod;life.tick=tick;c._prepare_language_query=prep;life.hippo.language_evidence=evid
        try:
            pad=(4-int(life.hippo.theta._token_index%8)-len(hist)-gap)%8
            for _ in range(pad):observe(c,hf,DUMMY)
            for i,text in enumerate(hist):
                if gap and i==1:observe(c,hf,DUMMY)
                rows.append(seal(observe(c,hf,text)))
            r=o.generate_response(src,max_tokens=1,query_preparation_mode='consistent');after=clock(c)
        finally:dh.retrieve_multiprobe=orig_d;h.modality_codes=orig_m;life.tick=orig_t;c._prepare_language_query=orig_p;life.hippo.language_evidence=orig_e
        assert after-t0==len(events)
    assert clock(c)==t0 and wt(h)==weights and dh.episode_slot_codes==codes and int(c.spiking_language_loop.total_updates)==s0
    for call in calls:
        if call['top_k']==5:
            event=next(e for e in events if e['tick']==call['tick']);assert event['recalled']==call['chosen']['top_episode_ids']
    return dict(arm=arm,source=src,history=rows,onset=phase['onset'],gap=gap,ticks=after-t0,events=events,calls=calls,evidence=evidence,decoder=r.get('selected_decoder_decision_token_ids',[]))

def run(a):
    seed=173;o,c,h,hf=setup(a,seed);txt,A,B=BASE[0]
    tasks=[(txt,(A,B),'ready'),(txt,(B,A),'ready'),(txt,(A,B),'ready'),('other source',(DUMMY,NOVEL),'done')]
    rows=[attempt(o,c,h,hf,i,*task) for i,task in enumerate(tasks)];first=rows[0]['eid'];queries=[]
    flags=[(c,'learning_enabled'),(c.life,'learning_enabled'),(c.spiking_language_loop,'learning_enabled'),(c,'online_learning_enabled'),(c,'dialogue_writes_enabled'),(c,'external_online_learning_allowed')]
    for stage in ('before_conflict','after_conflict'):
        if stage=='after_conflict':rows.append(attempt(o,c,h,hf,4,txt,(B,A),'done'))
        idx=OccurrenceIndex(h,c._id_to_token_raw,rows);old=[getattr(x,k) for x,k in flags]
        for x,k in flags:setattr(x,k,False)
        try:
            for hist,gap,target in (((A,B),False,first),((B,A),False,first if stage=='before_conflict' else None),((DUMMY,NOVEL),False,None),((A,B),True,None)):
                g=[query(o,c,h,hf,idx,txt,hist,arm,gap) for arm in ('stock','occurrence')]
                for x in g:x.update(stage=stage,target=target)
                lp=[e for e in g[0]['events'] if e['phase']=='source'];rp=[e for e in g[1]['events'] if e['phase']=='source'];assert len(lp)==len(rp)==2
                assert all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context')) for x,y in zip(lp,rp))
                assert any(x['top_k']==5 for x in g[1]['calls'])
                live={eid for x in g[1]['calls'] if x['top_k']==5 for eid in x['chosen']['top_episode_ids']}
                assert live==({target} if target is not None else set())
                queries.extend(g);print(stage,hist,gap,target,flush=True)
        finally:
            for (x,k),value in zip(flags,old):setattr(x,k,value)
    return dict(seed=seed,owners=len(h.episodes),attempts=len(rows),sll=int(c.spiking_language_loop.total_updates),training_ticks=clock(c),physical_ticks=clock(c)+sum(x['ticks'] for x in queries),public_calls=len(queries),data=rows,queries=queries)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a);(a.dir/'occurrence_live.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
