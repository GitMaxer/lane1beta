"""Actual qualified shared-suffix context transfer with independently verified owner/positions."""
import argparse,copy,json
from pathlib import Path
import torch
from frequency_credit import run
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
    output=a.dir;a.dir=a.prior
    try:o,c,base=run(a,seed,True,return_core=True)
    finally:a.dir=output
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
    training_ticks=clock(c)-start;idx=ScopedLedger(h,v,owners);post=[]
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
    queries=[]
    for i,(src,hist,kind,eid,expected,opp) in enumerate(tests):
        group=[];unconditional=kind=='lexical'
        arms=[('position_lease','stock','stock',0),('position_lease','source_ach_low','stock',0),('position_lease','source_ach_high','stock',0),('position_lease','source_ne_low','stock',0),('position_lease','source_ne_high','stock',0),('position_lease','stock','stock',1)]
        for arm,chemical,son,extra in arms:
            q=epistemic_query(o,c,h,hf,idx,src,hist,arm,kind if not unconditional else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=unconditional,chemical=chemical,son_mode=son,extra_windows=extra)
            ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
            q.update(i=i,expected_owner=eid,kind='lexical' if unconditional else 'known' if expected else 'negative',context_kind=kind,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok));group.append(q)
        for q in group[1:]:
            aa=[x for x in group[0]['events'] if x['phase']=='warm'];bb=[x for x in q['events'] if x['phase']=='warm'];assert len(aa)==len(bb) and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh','scalar')) for x,y in zip(aa,bb))
            if q['chemical']=='stock':
                aa=[x for x in group[0]['events'] if x['phase']=='source'];bb=[x for x in q['events'] if x['phase']=='source'];assert len(aa)==len(bb)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh','scalar')) for x,y in zip(aa,bb))
        # Experimental observer cannot change stock/position baseline decisions archived in Wave17.
        if not unconditional:
            prior_query=[z for z in prior_transfer['queries'] if z['i']==i and z['arm']=='position_lease']
            for z in prior_query:
                match=next(q for q in group if q['arm']==z['arm'] and q['chemical']=='stock' and q['son_mode']=='stock' and q['extra_windows']==0)
                assert match['decoder']==z['decoder'] and match['ticks']==z['ticks'] and [d['full_logit_sha'] for d in match['distributions']]==[d['full_logit_sha'] for d in z['distributions']]
        queries.extend(group);print('source',seed,i,kind,[(q['arm'],q['chemical'],q['son_mode'],q['decoder'],q['byte_complete']) for q in group],flush=True)
    return dict(seed=seed,base=base,controls=post,owners=data,positions=positions,queries=queries,training_ticks=clock(c),physical_ticks=base['physical_ticks']+training_ticks+sum(q['ticks'] for q in post+queries),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(post)+len(queries),teacher_calls=base['teacher_calls'],projector_before=w0,projector_after=sha(l.w_projector))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed);(a.dir/f'source_{a.seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
