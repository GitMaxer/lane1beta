"""Literal-identical final text and independently witnessed reversed participant roles."""
import argparse,copy,json,collections
from pathlib import Path
import torch
from frequency_credit import run
from actual import train,probe
from context_live import ref_code,geometry
from scoped import ScopedLedger
from history_role import HistoryRoleScope,resolve_with_history
from role_live import role_query
from probe import clock,sha,PIN
from literal_ledger import row_fingerprint,source_from_key
from span_receipt import inspect_own_prefix
from layout import raw
from frame import forms
from ziwago.organism.trainer_handoff import runtime_source_sha256
DUMMY='ambient daylight observation';NOVEL='unseen purple mountain'
NAMES={193:('Rina','Oleg','Svet','Ivo','Zora'),180:('Mira','Петър','Nils','花','أمين')}

def neutral(r,a,b,reverse_fields=False):return f'participants={a},{b}|relation={r}' if reverse_fields else f'relation={r}|participants={a},{b}'
def hist(a,b):return ('agent='+a,'patient='+b)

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
    A,B,C,D,E=NAMES[seed];fixed=neutral('follow',A,B);tasks=[(fixed,('follow',A,B),0,'known'),(fixed,('follow',B,A),1,'known'),(forms(('greet',C,D))[0],('greet',C,D),0,'known'),(forms(('greet',D,C))[0],('greet',D,C),1,'known'),(neutral('visit',A,B),('visit',A,B),1,'known'),(neutral('help',A,D),('help',A,D),0,'ambiguous_conflict'),(forms(('help',A,D))[0],('help',A,D),1,'ambiguous_conflict'),(neutral('greet',A,C),('greet',A,C),0,'ambiguous_same_payload'),(forms(('greet',A,C))[2],('greet',A,C),0,'ambiguous_same_payload')]
    for i,(src,frame,j,kind) in enumerate(tasks):
        hs=hist(frame[1],frame[2]);x=base['cases'][j];r=writer(o,c,src,x['alternative'],'history-role-'+str(i),80+i,'hippocampus',hs,hf);assert r['accepted']
        check,reason=resolve_with_history(src,v,c.encode_text(src),r['history'],r['onset'],event_mode);assert check['frame']==frame and reason=='independently_witnessed_roles'
        eid=r['eid'];pp=[]
        for b in r['rows']:
            cert=inspect_own_prefix(h,v,eid,r['fingerprint'],b['prefix'],es,r['rows']);assert cert['status']=='exact_native_prefix'
            pp.append(dict(prefix=b['prefix'],target=b['receipt']['target_token_id'],certified=True,prediction=b['state']['prediction'],prediction_sha=b['state']['prediction_sha'],receipt=b['receipt'],before=b['before'],after=b['after']))
        positions[eid]=pp;owners[eid]=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=r['history'],history_codes=[z['source_code'] for z in r['history']],onset=r['onset'],fingerprint=r['fingerprint'],declared_frame=frame)
        data.append(dict(r,kind=kind,order=j,declared_frame=frame,writer_role_witness=check));print('history train',seed,i,eid,clock(c),flush=True)
    assert w0==sha(l.w_projector) and s0==int(l.total_updates) and geometry(hf)==geom
    training_ticks=clock(c)-start;literal=ScopedLedger(h,v,owners,event_mode=event_mode);role=HistoryRoleScope(c,h,hf,owners,event_mode=event_mode);post=[]
    for i,x in enumerate(base['cases']):
        for hh in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            post.append(probe(o,c,('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'],x['alternative']+[es],hh,False,max_tokens=5))
    c.learning_enabled=False;c.life.learning_enabled=False;l.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    tests=[]
    for r in data:
        if r['kind']!='known':continue
        f=tuple(r['declared_frame']);hh=[z['text'] for z in r['history']];target=r['targets'];opp=base['cases'][1-r['order']]['alternative'][0]
        case=[(r['source'],'same_text' if r['source']==fixed else 'exact'),(neutral(f[0],f[2],f[1],True),'participants_alias'),(forms(f)[1],'passive_alias'),(forms(f)[0],'active_alias')]
        if event_mode:case=[case[0],case[2]]
        for text,kind in dict(case).items():tests.append((text,hh,kind,r['eid'],target,opp))
        if r['eid']==data[0]['eid']:tests.append((forms(f)[1],[DUMMY,*hh],'leading_alias',r['eid'],target,opp))
    neg=[(fixed,[NOVEL,'patient='+B],'missing_role'),(fixed,['agent='+A,'agent='+B],'duplicate_role'),(fixed,list(hist(C,B)),'wrong_participant'),(forms(('follow',A,B))[0],list(hist(B,A)),'text_witness_conflict'),(forms(('follow',B,A))[1],list(hist(A,B)),'text_witness_conflict'),(fixed,list(reversed(hist(A,B))),'unobserved_event_order'),(fixed,list(hist(A,B)),'gap'),(f'relation=follow|participants={A},{A}',list(hist(A,B)),'duplicate_participant'),(neutral('help',A,D),list(hist(A,D)),'ambiguous_conflict'),(forms(('help',A,D))[1],list(hist(A,D)),'ambiguous_conflict_alias'),(neutral('greet',A,C),list(hist(A,C)),'ambiguous_same_payload'),(forms(('greet',A,C))[1],list(hist(A,C)),'ambiguous_same_payload_alias')]
    if event_mode:neg=[x for i,x in enumerate(neg) if i in (0,2,3,6,9,11)]
    tests.extend((s,h,k,None,None,None) for s,h,k in neg)
    for i,x in enumerate(base['cases']):tests.append((('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'],[],'lexical',next(eid for eid,z in owners.items() if z['source']==(('emit direction ' if seed==180 else 'emit ordered literal ')+x['word'])),x['alternative']+[es],base['cases'][1-i]['alternative'][0]))
    queries=[]
    for i,(src,hh,kind,eid,expected,opp) in enumerate(tests):
        group=[];unconditional=kind=='lexical';arms=(('stock',literal,'stock',False),('literal',literal,'position_lease',False),('witness_raw',role,'position_lease',False),('witness_reference',role,'position_lease',True)) if not unconditional else (('literal',literal,'position_lease',False),('witness_raw',role,'position_lease',False),('witness_reference',role,'position_lease',True))
        for mode,idx,arm,ref in arms:
            q=role_query(o,c,h,hf,idx,src,hh,arm,'gap' if kind=='gap' else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=unconditional,frame_reference=ref)
            ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
            observed,why=(None,'unconditional') if unconditional else resolve_with_history(src,v,c.encode_text(src),q['history'],q['onset'],event_mode)
            q.update(i=i,mode=mode,expected_owner=eid,kind='lexical' if unconditional else 'known' if expected else 'negative',context_kind=kind,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok),resolved_frame=observed,role_reason=why);group.append(q)
        for q in group[1:]:
            aa=[x for x in group[0]['events'] if x['phase']=='source'];bb=[x for x in q['events'] if x['phase']=='source'];assert len(aa)==len(bb)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(aa,bb));assert q['history']==group[0]['history']
        queries.extend(group);print('history query',seed,i,kind,[(q['mode'],q['role_reason'],q['lease_owner'],q['decoder'],q['byte_complete']) for q in group],flush=True)
    return dict(seed=seed,event_mode=event_mode,base=base,controls=post,owners=data,positions=positions,queries=queries,training_ticks=clock(c),physical_ticks=base['physical_ticks']+training_ticks+sum(q['ticks'] for q in post+queries),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(post)+len(queries)+(2*len(data)+sum(len(q['history']) for q in queries) if event_mode else 0),teacher_calls=base['teacher_calls'],projector_before=w0,projector_after=sha(l.w_projector),same_final_text=fixed)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--public-events',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a,a.seed,a.public_events);(a.dir/f'history_{a.seed}{"_public" if a.public_events else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
