"""Actual multi-token conditional source owner plus verified position observations."""
import argparse,copy,json
from pathlib import Path
import torch
from ziwago.app.data import TokenizedDialogPair
from sequence import run,FIXTURE,HIST,free_sequence
from trajectory_live import trajectory_query
from context_live import observe,ref_code,exact,history_key,geometry
from event_live import public_observe
from event_receipt import event_key
from scoped import ScopedLedger
from literal_ledger import row_fingerprint
from probe import clock,sha,wt,PIN
from control import vals
ARMS=('stock','guard','head','lease','position_native','position_lease')
FAMILIES={
182:[('resolve identity','the teacher follows the pupil','the pupil follows the teacher'),('resolve carrier','the pilot visits the doctor','the doctor visits the pilot')],
184:[('choose ordered direction','the actor sees the driver','the driver sees the actor'),('choose final alignment','the baker helps the diver','the diver helps the baker')]
}
DUMMY='unrelated daylight observation';NOVEL='unseen purple mountain'
def train_conditional(o,c,h,hf,seed,base,event_mode):
    owners={};data=[];positions={};geom=geometry(hf);w0=sha(c.spiking_language_loop.w_projector);s0=int(c.spiking_language_loop.total_updates);tstart=clock(c)
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source=next(x['source'] for x in base['owners'] if x['eid']==eid)
        assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    tasks=[]
    for fam,(src,A,B) in enumerate(FAMILIES[seed]):
        for j in ((0,1) if (seed+fam)%2 else (1,0)):
            tasks.append((src,(A,B) if j==0 else (B,A),FIXTURE[seed][j][1],fam,j,'known'))
    tasks.extend((('shared conditional source',(DUMMY,NOVEL),FIXTURE[seed][j][1],-1,j,'ambiguous') for j in (0,1)))
    for j,(src,hist,response,fam,order,kind) in enumerate(tasks):
        t0=clock(c);n0=len(h.episodes);ss=int(c.spiking_language_loop.total_updates)
        obs=[public_observe(o,c,hf,x) if event_mode else observe(c,hf,x) for x in hist];onset=clock(c)+1
        old_p=c._prepare_language_query;old_votes=c._episodic_language_votes;old_record=c.life.record_credit;pre=[];records=[];prep_seen=[]
        def prep(*args,**kw):
            assert clock(c)+1==onset and (event_key(obs,onset,c._id_to_token_raw) if event_mode else history_key(obs,onset))==hist
            r=old_p(*args,**kw);q=c.life._last_hippo.hippo;prep_seen.append(dict(ec=sha(q.ec),dg=sha(q.dg),ca3=sha(q.ca3),context=sha(h._context_ema)));return r
        def votes(q,prefix):
            p=c.life._last_hippo;pred=p.predicted_next;v=old_votes(q,prefix)
            pre.append(dict(before=clock(c),prefix=list(prefix),position=len(prefix),prediction=vals(pred) if pred is not None else None,
                            prediction_sha=sha(pred) if pred is not None else None,query_sha=sha(q),ca3=sha(p.hippo.ca3),context=sha(h._context_ema)))
            return v
        def record(core,cue,co,loss,*args,**kw):
            receipt=copy.deepcopy(kw['learning_receipt']);r=old_record(core,cue,co,loss,*args,**kw)
            records.append(dict(after=clock(c),receipt=receipt,cue_sha=sha(cue),terminal=bool(kw.get('store_hippocampus')),accepted=bool(r)))
            return r
        c._prepare_language_query=prep;c._episodic_language_votes=votes;c.life.record_credit=record
        p=TokenizedDialogPair('wave16-position-'+str(j),exact(' '+src),c.encode_text(response));targets=[*p.response_ids,c.eos_token_id]
        try:r=o.train_wave_with_neuromodulator_reward([p],100+j,training_modules='hippocampus',query_preparation_mode='consistent')
        finally:c._prepare_language_query=old_p;c._episodic_language_votes=old_votes;c.life.record_credit=old_record
        st=r['pair_training_statuses'][0];assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n0+1 and len(pre)==len(records)==len(targets) and len(prep_seen)==1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*p.stimulus_ids,-1,*targets]))
        assert [sha(x) for x in (*ep[:3],ep[5]['query_context'])]==[prep_seen[0][m] for m in ('ec','dg','ca3','context')]
        assert pre[0]['prediction_sha']==sha(ep[5]['query_ca3_prediction'])
        cert=[]
        for i,(before,after,target) in enumerate(zip(pre,records,targets)):
            receipt=after['receipt'];assert receipt==st['token_credit_receipts'][i] and receipt['target_position']==i and receipt['target_token_id']==target and receipt['prefix_ids']==targets[:i]
            assert before['prefix']==targets[:i] and before['before']<after['after'] and before['query_sha']==sha(ep[5]['query'])
            assert after['terminal']==(i==len(targets)-1) and after['accepted']==(i==len(targets)-1)
            if i:assert before['before']==records[i-1]['after']
            cert.append(dict(before,target=target,after=after['after'],receipt=receipt,cue_sha=after['cue_sha'],certified=True))
        positions[eid]=cert
        w=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=obs,history_codes=[x['source_code'] for x in obs],onset=onset,fingerprint=row_fingerprint(ep),
               response=targets,family=fam,order=order,kind=kind,before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-ss,positions=len(cert))
        data.append(w);owners[eid]=w;print('position train',seed,j,clock(c),len(cert),flush=True)
    assert int(c.spiking_language_loop.total_updates)==s0 and sha(c.spiking_language_loop.w_projector)==w0 and geometry(hf)==geom
    return owners,data,positions,dict(ticks=clock(c)-tstart,sll=0,projector_before=w0,projector_after=sha(c.spiking_language_loop.w_projector),public_calls=2*len(data) if event_mode else 0)

def evaluate(a,seed,arm,mode):
    a.waves=4 if mode=='early' else 12;a.prefix_role=(mode=='early')
    o,c,base=run(a,seed,arm,return_core=True);h=c.life.hippo.episodic
    extra=1 if mode=='recovery' else 0
    controls=[free_sequence(o,c,*FIXTURE[seed][i],hist,extra_windows=extra) for hist in HIST for i in (0,1)] if extra else base['final']
    eligible=all(x['correct'] for x in controls)
    if not eligible:
        return dict(seed=seed,arm=arm,mode=mode,eligible=False,control=base,controls=controls,physical_ticks=base['physical_ticks']+(sum(x['ticks'] for x in controls) if extra else 0),
                    training_ticks=base['training_ticks'],sll=base['sll'],verified_owners=base['verified_owners'],public_calls=base['public_calls']+(len(controls) if extra else 0),teacher_calls=base['teacher_calls'],queries=[])
    event_mode=seed==184;hf=copy.deepcopy(h);owners,data,positions,train=train_conditional(o,c,h,hf,seed,base,event_mode);idx=ScopedLedger(h,c._id_to_token_raw,owners,event_mode=event_mode)
    post=[free_sequence(o,c,*FIXTURE[seed][i],hist,extra_windows=extra) for hist in HIST for i in (0,1)]
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    plan=[]
    for w in data:
        if w['kind']=='known':
            hs=[x['text'] for x in w['history']];expected=w['response'];opp=c.encode_text(FIXTURE[seed][1-w['order']][1])[0]
            plan.append((w['source'],hs,'exact',w['eid'],expected,opp))
            if w['order']==0:
                plan.append((w['source'],[DUMMY,*hs],'leading',w['eid'],expected,opp))
                plan.append((w['source'],[NOVEL,hs[-1]],'unknown_history',None,None,None))
    plan.extend([('shared conditional source',[DUMMY,NOVEL],'ambiguous',None,None,None),
                 ('unknown source',[DUMMY,NOVEL],'unknown_source',None,None,None),
                 (data[0]['source'],[x['text'] for x in data[0]['history']],'gap',None,None,None)])
    rows=[]
    for i,(src,hist,variant,owner,expected,opp) in enumerate(plan):
        g=[trajectory_query(o,c,h,hf,idx,src,hist,a,variant,expected[0] if expected else None,opp,max_tokens=len(expected) if expected else len(base['final'][0]['expect']),
                            expected=expected,position_rows=positions,extra_windows=extra) for a in (('guard','lease','lease_mix','position_lease','position_mix') if getattr(a,'mix',False) else ARMS)]
        for x in g:x.update(seed=seed,i=i,target_owner=owner,kind='known' if expected else 'negative')
        for x in g[1:]:
            a0=[e for e in g[0]['events'] if e['phase']=='source'];a1=[e for e in x['events'] if e['phase']=='source']
            assert len(a0)==len(a1)==2 and all(all(p[k]==q[k] for k in ('input','ec','dg','ca3','context','mesh')) for p,q in zip(a0,a1))
        rows.extend(g);print('position live',seed,mode,i,len(plan),variant,[x['decoder'] for x in g],flush=True)
    return dict(seed=seed,arm=arm,mode=mode,eligible=True,event_mode=event_mode,extra_windows=extra,control=base,controls=controls,post_controls=post,training=train,
                owners=data,positions=positions,queries=rows,training_ticks=clock(c),physical_ticks=base['physical_ticks']+train['ticks']+sum(x['ticks'] for x in post+rows)+(sum(x['ticks'] for x in controls) if extra else 0),
                sll=int(c.spiking_language_loop.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+(len(controls) if extra else 0)+len(post)+len(rows)+train['public_calls']+(sum(len(q['history']) for q in rows) if event_mode else 0),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',required=True);p.add_argument('--mode',choices=['standard','early','recovery'],required=True);p.add_argument('--mix',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed,a.arm,a.mode);(a.dir/f'position_{a.seed}_{a.mode}{"_mix" if a.mix else ""}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
