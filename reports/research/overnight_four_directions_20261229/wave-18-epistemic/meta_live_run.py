"""Actual qualified shared-suffix context transfer with independently verified owner/positions."""
import argparse,copy,json
from pathlib import Path
import torch
from frequency_credit import run
import frequency_credit
from meta_capture import start as start_meta
from meta_replay import replay, evaluate_frames
from actual import train,probe
from context_live import ref_code,geometry
from scoped import ScopedLedger
from epistemic_live import epistemic_query
from probe import clock,sha,PIN
from literal_ledger import row_fingerprint,source_from_key
from span_receipt import inspect_own_prefix
from layout import raw
from ziwago.organism.trainer_handoff import runtime_source_sha256
DUMMY='ambient daylight observation';NOVEL='unseen purple mountain'
FAM={193:[('resolve label choice','the guide follows the guest','the guest follows the guide'),('resolve carrier label','the driver visits the pilot','the pilot visits the driver')],194:[('resolve word assignment','the child helps the parent','the parent helps the child'),('resolve relation label','the teacher sees the baker','the baker sees the teacher')]}

def evaluate(a,seed):
    output=a.dir;a.dir=a.prior;native_setup=frequency_credit.setup;capture={}
    def setup_hook(a,seed):
        o,c=native_setup(a,seed);capture['stop']=start_meta(c);return o,c
    frequency_credit.setup=setup_hook
    try:o,c,base=run(a,seed,True,return_core=True)
    finally:a.dir=output;frequency_credit.setup=native_setup
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id;assert all(q['complete'] for q in base['free'])
    prior=json.loads((a.prior/f'frequency_{seed}_scaled.json').read_text())['result'];prior_transfer=json.loads((a.prior/f'frequency_transfer_{seed}.json').read_text())['result'];assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==prior # deterministic exact replay
    hf=copy.deepcopy(h);geom=geometry(hf);w0=sha(l.w_projector);s0=int(l.total_updates);start=clock(c);owners={};data=[];positions={}
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source,_=source_from_key(v,ep[5]['key']);source=source.decode();assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    plan=[]
    for f,(src,A,B) in enumerate(FAM[seed]):
        for j in ((0,1) if (seed+f)%2 else (1,0)):plan.append((src,(A,B) if j==0 else (B,A),j,f,'known'))
    plan.extend(('shared conditional source',(DUMMY,NOVEL),j,-1,'ambiguous') for j in (0,1))
    for i,(src,hist,j,f,kind) in enumerate(plan):
        x=base['cases'][j];r=train(o,c,src,x['alternative'],'frequency-transfer-'+str(i),80+i,'hippocampus',hist,hf);assert r['accepted']
        eid=r['eid'];pp=[]
        for b in r['rows']:
            cert=inspect_own_prefix(h,v,eid,r['fingerprint'],b['prefix'],es,r['rows']);assert cert['status']=='exact_native_prefix'
            pp.append(dict(prefix=b['prefix'],target=b['receipt']['target_token_id'],certified=True,prediction=b['state']['prediction'],prediction_sha=b['state']['prediction_sha'],receipt=b['receipt'],before=b['before'],after=b['after']))
        positions[eid]=pp;owners[eid]=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=r['history'],history_codes=[z['source_code'] for z in r['history']],onset=r['onset'],fingerprint=r['fingerprint'])
        data.append(dict(r,kind=kind,order=j,family=f));print('frequency conditional train',seed,i,eid,clock(c),flush=True)
    assert w0==sha(l.w_projector) and s0==int(l.total_updates) and geometry(hf)==geom
    training_ticks=clock(c)-start;initial,frames,final=capture['stop']();assert len(frames)==clock(c) and [x['tick'] for x in frames]==list(range(1,clock(c)+1));idx=ScopedLedger(h,v,owners);post=[]
    for i,x in enumerate(base['cases']):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            post.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[es],hist,False,max_tokens=5))
    c.learning_enabled=False;c.life.learning_enabled=False;l.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    tests=[]
    for r in data:
        if r['kind']=='known':
            hs=[z['text'] for z in r['history']];target=r['targets'];opp=base['cases'][1-r['order']]['alternative'][0]
            tests.append((r['source'],hs,'exact',r['eid'],target,opp))
            if r['order']==0:
                tests.append((r['source'],[DUMMY,*hs],'leading',r['eid'],target,opp));tests.append((r['source'],[NOVEL,hs[-1]],'unknown_history',None,None,None))
    tests.extend([('shared conditional source',[DUMMY,NOVEL],'ambiguous',None,None,None),('unknown source',[DUMMY,NOVEL],'unknown_source',None,None,None),(data[0]['source'],[z['text'] for z in data[0]['history']],'gap',None,None,None)])
    # Add known learned unconditional lexical controls with actual memory lanes disabled.
    for i,x in enumerate(base['cases']):
        tests.append(('emit ordered literal '+x['word'],[], 'lexical',next(eid for eid,z in owners.items() if z['source']=='emit ordered literal '+x['word']),x['alternative']+[es],base['cases'][1-i]['alternative'][0]))
    import statistics
    scale=statistics.median(max(0.,x['raw_total']) for x in frames if x['training_active'] and x['measurement_available']) if seed==193 else json.loads((a.dir/'meta_flag_193.json').read_text())['result']['scale']
    assert scale>0
    stock,stock_rep=replay(initial,frames,scale,False);shadow,shadow_rep=replay(initial,frames,scale,True)
    assert stock_rep['final']['w_out']==final['w_out'] and stock_rep['final']['b_out']==final['b_out'] and stock_rep['final']['hstate']==final['hstate'] and stock_rep['final']['err_hist']==final['err_hist'] and stock_rep['final']['conf_hist']==final['conf_hist']
    queries=[];m=c.son_column.meta_head;w_native=m.w_out.detach().clone();b_native=m.b_out.detach().clone();assert sha(w_native)==final['w_out'] and sha(b_native)==final['b_out'];assert sha(shadow.h_state)==sha(m.h_state)
    selected=[0,1,8,9,11]
    for i,(src,hist,kind,eid,expected,opp) in enumerate(tests):
        if i not in selected:continue
        group=[];unconditional=kind=='lexical'
        for mode in ('stock','normalized'):
            if mode=='normalized':m.w_out.copy_(shadow.w_out);m.b_out.copy_(shadow.b_out)
            try:q=epistemic_query(o,c,h,hf,idx,src,hist,'position_lease',kind if not unconditional else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=unconditional,capture_meta=True,action_mode='typed')
            finally:m.w_out.copy_(w_native);m.b_out.copy_(b_native)
            assert sha(m.w_out)==final['w_out'] and sha(m.b_out)==final['b_out'] and sha(l.w_projector)==w0
            ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
            q.update(i=i,meta_mode=mode,expected_owner=eid,kind='lexical' if unconditional else 'known' if expected else 'negative',context_kind=kind,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok));group.append(q)
        queries.extend(group);print('meta live',seed,i,kind,[(q['meta_mode'],q['decoder'],q['byte_complete'],q['action_probe']['eligible'],q['action_probe']['outcome']['selection_status'],q['action_probe']['ticks'],[round(z['confidence'],4) for z in q['events'] if z['phase']=='source']) for q in group],flush=True)
    return dict(seed=seed,base=base,controls=post,owners=data,positions=positions,queries=queries,training_ticks=clock(c),physical_ticks=base['physical_ticks']+training_ticks+sum(q['ticks'] for q in post+queries),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(post)+len(queries),teacher_calls=base['teacher_calls'],projector_before=w0,projector_after=sha(l.w_projector),scale=scale,captured_training_frames=frames,actual_final_meta=final,stock_replay=stock_rep,shadow_replay=shadow_rep,actual_meta_restored=dict(w_out=sha(m.w_out),b_out=sha(m.b_out)),action_requests=len(queries),action_ticks=sum(q['action_probe']['ticks'] for q in queries))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed);(a.dir/f'meta_live_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
