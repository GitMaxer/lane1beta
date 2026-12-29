"""Actual qualified lexical native checkpoint / new typed role witnesses / native output."""
import argparse,copy,json,collections
from pathlib import Path
import torch
from frequency_credit import run
from actual import train,probe
from context_live import ref_code,geometry
from scoped import ScopedLedger
from role_scope import RoleScope
from role_live import role_query
from probe import clock,sha,PIN
from literal_ledger import row_fingerprint,source_from_key
from span_receipt import inspect_own_prefix
from layout import raw
from frame import witness,forms
from ziwago.organism.trainer_handoff import runtime_source_sha256
DUMMY='ambient daylight observation';NOVEL='unseen purple mountain'
NAMES={193:('Ada','Boris','Cora','Daryl','Evelyn'),194:('Ира','Лев','Mina','李','أمين'),180:('Nora','Ivan','Кир','花','Omar')}
HIST={193:('the archive opens','the signal arrives'),194:('ordinary weather report','the atlas is open'),180:('the library opens','the visitor waits')}

def plans(seed):
    a,b,c,d,e=NAMES[seed];h0=HIST[seed];h1=h0[::-1]
    tasks=[(('follow',a,b),h0,0,'known',0),(('follow',b,a),h0,1,'known',0),(('greet',c,d),h0,0,'known',0),(('visit',c,d),h0,1,'known',0),(('follow',a,b),h1,1,'known',0),
           (('help',a,d),h0,0,'ambiguous_conflict',0),(('help',a,d),h0,1,'ambiguous_conflict',1),(('follow',c,a),h0,0,'ambiguous_same_payload',0),(('follow',c,a),h0,0,'ambiguous_same_payload',2)]
    return tasks

def evaluate(a,seed,event_mode=False):
    output=a.dir;a.dir=a.prior
    try:o,c,base=run(a,seed,True,return_core=True)
    finally:a.dir=output
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id;assert all(q['complete'] for q in base['free'])
    prior=json.loads((a.prior/f'frequency_{seed}_scaled.json').read_text())['result'];assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==prior
    hf=copy.deepcopy(h);geom=geometry(hf);w0=sha(l.w_projector);s0=int(l.total_updates);start=clock(c);owners={};data=[];positions={}
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source,_=source_from_key(v,ep[5]['key']);source=source.decode();assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    if event_mode:
        from public_train import train_public as writer
    else:writer=train
    for i,(frame,hist,j,kind,form) in enumerate(plans(seed)):
        src=forms(frame)[form];check,why=witness(src,v,c.encode_text(src));assert check['frame']==frame
        x=base['cases'][j];r=writer(o,c,src,x['alternative'],'role-witness-'+str(i),80+i,'hippocampus',hist,hf);assert r['accepted']
        eid=r['eid'];pp=[]
        for b in r['rows']:
            cert=inspect_own_prefix(h,v,eid,r['fingerprint'],b['prefix'],es,r['rows']);assert cert['status']=='exact_native_prefix'
            pp.append(dict(prefix=b['prefix'],target=b['receipt']['target_token_id'],certified=True,prediction=b['state']['prediction'],prediction_sha=b['state']['prediction_sha'],receipt=b['receipt'],before=b['before'],after=b['after']))
        positions[eid]=pp;owners[eid]=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=r['history'],history_codes=[z['source_code'] for z in r['history']],onset=r['onset'],fingerprint=r['fingerprint'],declared_frame=frame)
        data.append(dict(r,kind=kind,order=j,declared_frame=frame,form=form,writer_role_witness=check));print('role train',seed,i,eid,clock(c),flush=True)
    assert w0==sha(l.w_projector) and s0==int(l.total_updates) and geometry(hf)==geom
    training_ticks=clock(c)-start;literal=ScopedLedger(h,v,owners,event_mode=event_mode);role=RoleScope(c,h,hf,owners,event_mode=event_mode);post=[]
    for i,x in enumerate(base['cases']):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            post.append(probe(o,c,('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'],x['alternative']+[es],hist,False,max_tokens=5))
    c.learning_enabled=False;c.life.learning_enabled=False;l.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    tests=[]
    for r in data:
        if r['kind']!='known':continue
        hs=[z['text'] for z in r['history']];target=r['targets'];opp=base['cases'][1-r['order']]['alternative'][0]
        for form,src in enumerate(forms(tuple(r['declared_frame']))):tests.append((src,hs,'exact' if form==0 else 'alias',r['eid'],target,opp,form))
        if r['eid']==data[0]['eid']:tests.append((forms(tuple(r['declared_frame']))[1],[DUMMY,*hs],'leading_alias',r['eid'],target,opp,1))
    # Genuine structurally conflicting or incomplete source: no expected answer or source owner.
    a0,b0,c0,d0,e0=NAMES[seed];h0=list(HIST[seed]);known_src=forms(('follow',a0,b0))[1]
    neg=[(forms(('follow',a0,e0))[0],h0,'unknown_filler'),(forms(('greet',d0,c0))[1],h0,'unobserved_swap'),(f'{a0} does not follow {b0}',h0,'negation'),(f'relation=follow|agent={a0}|agent={b0}',h0,'duplicate_role'),(f'agent={a0}|patient={b0}',h0,'missing_relation'),(f'{a0} followed by {b0}',h0,'malformed_passive'),(forms(('help',a0,d0))[0],h0,'ambiguous_conflict'),(forms(('help',a0,d0))[3],h0,'ambiguous_conflict_alias'),(forms(('follow',c0,a0))[2],h0,'ambiguous_same_payload'),(forms(('follow',c0,a0))[1],h0,'ambiguous_same_payload_alias'),(known_src,[NOVEL,h0[-1]],'unknown_history'),(known_src,h0,'gap')]
    if event_mode:
        # Independent actual public history panel with fewer exact/form variants but all crucial contrasts.
        tests=[x for x in tests if x[6] in (0,1)]
        neg=[z for z in neg if z[2] in ('unknown_filler','unobserved_swap','ambiguous_conflict_alias','ambiguous_same_payload_alias','unknown_history','gap')]
    tests.extend((s,h,k,None,None,None,-1) for s,h,k in neg)
    for i,x in enumerate(base['cases']):tests.append((('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'],[],'lexical',next(eid for eid,z in owners.items() if z['source']==(('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'])),x['alternative']+[es],base['cases'][1-i]['alternative'][0],-1))
    queries=[]
    for i,(src,hist,kind,eid,expected,opp,form) in enumerate(tests):
        panel=getattr(a,'recovery_panel',False)
        # Predeclared small panel: opposite directed roles across three source forms, ambiguity/gap and lexical anchors.
        if panel and not (i in (0,1,2,5,6,7) or kind in ('ambiguous_conflict_alias','ambiguous_same_payload_alias','gap','lexical')):continue
        group=[];unconditional=kind=='lexical';arms=(('stock',literal,'stock',False),('literal',literal,'position_lease',False),('frame_raw',role,'position_lease',False),('frame_reference',role,'position_lease',True)) if not unconditional else (('literal',literal,'position_lease',False),('frame_raw',role,'position_lease',False),('frame_reference',role,'position_lease',True))
        if panel:arms=tuple((f'frame_recovery_{n}',role,'position_lease',True) for n in (0,1,4))
        for mode,idx,arm,ref in arms:
            q=role_query(o,c,h,hf,idx,src,hist,arm,'gap' if kind=='gap' else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=unconditional,frame_reference=ref,extra_windows=int(mode.rsplit('_',1)[-1]) if panel else 0)
            ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
            q.update(i=i,mode=mode,expected_owner=eid,kind='lexical' if unconditional else 'known' if expected else 'negative',context_kind=kind,form=form,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok));group.append(q)
        for q in group[1:]:
            aa=[x for x in group[0]['events'] if x['phase']=='source'];bb=[x for x in q['events'] if x['phase']=='source'];assert len(aa)==len(bb)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(aa,bb))
            if event_mode:assert q['history']==group[0]['history']
        queries.extend(group);print('role query',seed,i,kind,[(q['mode'],q['lease_owner'],q['decoder'],q['byte_complete']) for q in group],flush=True)
    return dict(seed=seed,event_mode=event_mode,base=base,controls=post,owners=data,positions=positions,queries=queries,training_ticks=clock(c),physical_ticks=base['physical_ticks']+training_ticks+sum(q['ticks'] for q in post+queries),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(post)+len(queries)+(2*len(data)+sum(len(q['history']) for q in queries) if event_mode else 0),teacher_calls=base['teacher_calls'],projector_before=w0,projector_after=sha(l.w_projector))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--public-events',action='store_true');p.add_argument('--recovery-panel',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed,a.public_events);(a.dir/f'role_{a.seed}{"_public" if a.public_events else ""}{"_recovery" if a.recovery_panel else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
