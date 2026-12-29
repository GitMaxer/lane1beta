"""Actual native spiking-only training of directed source cases at a reproduced role bank."""
import argparse,collections,copy,json,math
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.app.data import TokenizedDialogPair
from frequency_credit import run as base_run
from actual import train,probe
from context_live import ref_code,geometry,observe
from role_scope import RoleScope
from role_live import role_query
from probe import clock,sha,PIN
from literal_ledger import row_fingerprint,source_from_key,snapshot
from span_receipt import inspect_own_prefix
from layout import raw
from frame import witness,forms
from span_credit import span_direction
from credit import project_eos
from witness import seal,validated
from receipt import classify
from run import plans,NAMES,HIST,DUMMY,NOVEL
from ziwago.organism.trainer_handoff import runtime_source_sha256

def same(a,b):return json.loads(json.dumps(a,ensure_ascii=False,allow_nan=False))==b

def setup(a,seed):
    out=a.dir;a.dir=a.prior
    try:o,c,base=base_run(a,seed,True,return_core=True)
    finally:a.dir=out
    arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'];assert same(base,arc['base'])
    h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id;hf=copy.deepcopy(h);w0=sha(l.w_projector);s0=int(l.total_updates);start=clock(c);owners={};data=[];positions={}
    for i,ep in enumerate(h.episodes):
        eid=ep[5]['dht_episode_id'];source,_=source_from_key(v,ep[5]['key']);source=source.decode();assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        owners[eid]=dict(eid=eid,source=source,source_code=ref_code(c,hf,source),history=None,history_codes=None,fingerprint=row_fingerprint(ep))
    for i,(frame,hist,j,kind,form) in enumerate(plans(seed)):
        src=forms(frame)[form];check,_=witness(src,v,c.encode_text(src));assert check['frame']==frame
        x=base['cases'][j];r=train(o,c,src,x['alternative'],'role-witness-'+str(i),80+i,'hippocampus',hist,hf);assert r['accepted']
        eid=r['eid'];pp=[]
        for b in r['rows']:
            cert=inspect_own_prefix(h,v,eid,r['fingerprint'],b['prefix'],es,r['rows']);assert cert['status']=='exact_native_prefix'
            pp.append(dict(prefix=b['prefix'],target=b['receipt']['target_token_id'],certified=True,prediction=b['state']['prediction'],prediction_sha=b['state']['prediction_sha'],receipt=b['receipt'],before=b['before'],after=b['after']))
        positions[eid]=pp;owners[eid]=dict(eid=eid,source=src,source_code=ref_code(c,hf,src),history=r['history'],history_codes=[z['source_code'] for z in r['history']],onset=r['onset'],fingerprint=r['fingerprint'],declared_frame=frame)
        data.append(dict(r,kind=kind,order=j,declared_frame=frame,form=form,writer_role_witness=check));assert same(data[-1],arc['owners'][i]);print('bank',seed,i,eid,clock(c),flush=True)
    assert w0==sha(l.w_projector) and s0==int(l.total_updates) and clock(c)==arc['training_ticks']
    return o,c,base,arc,hf,owners,data,positions,clock(c)-start

def panel(o,c,hf,owners,data,positions,base,seed):
    h=c.life.hippo.episodic;v=c._id_to_token_raw;es=c.eos_token_id;idx=RoleScope(c,h,hf,owners);rows=[];cases=[]
    for r in data[:2]:
        for form in (0,1,2):cases.append((forms(tuple(r['declared_frame']))[form],[z['text'] for z in r['history']],'train_source' if form==0 else 'heldout_form',r['eid'],r['targets'],base['cases'][1-r['order']]['alternative'][0]))
    a,b,c0,d,e=NAMES[seed];h0=list(HIST[seed]);cases.extend([(forms(('help',a,d))[3],h0,'ambiguous_conflict',None,None,None),(forms(('follow',c0,a))[1],h0,'ambiguous_same_payload',None,None,None),(forms(('follow',a,b))[1],h0,'gap',None,None,None)])
    for i,x in enumerate(base['cases']):
        source='emit ordered literal '+x['word'];eid=next(k for k,u in owners.items() if u['source']==source);cases.append((source,[],'lexical',eid,x['alternative']+[es],base['cases'][1-i]['alternative'][0]))
    for i,(src,hist,kind,eid,expected,opp) in enumerate(cases):
        q=role_query(o,c,h,hf,idx,src,hist,'position_lease','gap' if kind=='gap' else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=kind=='lexical',frame_reference=True,extra_windows=1)
        ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
        q.update(i=i,mode='frame_reference',expected_owner=eid,kind='lexical' if kind=='lexical' else 'known' if expected else 'negative',context_kind=kind,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok));assert q['lease_owner']==eid
        if eid is None:assert all(not e['head'] for d in q['distributions'] for e in d['evidence'])
        q['provenance']=classify(q,collections.Counter(o['source'] for o in data));rows.append(q)
    return rows

def training(o,c,hf,data,base,arm,waves):
    h=c.life.hippo.episodic;l=c.spiking_language_loop;es=c.eos_token_id;stored,version=snapshot(h);initial=l.w_projector.detach().clone();tokens=sorted(set(t for r in data[:2] for t in r['targets']));cols=[l.token_to_col[t] for t in tokens];prior=[]
    # Old lexical anchors only: actual teacher rows under empty history, never held-out role/alias output labels.
    for q in base['teacher']:
        if q['history']:continue
        for row,t in zip(q['rows'],q['targets']):
            x=l.decoder_input(torch.as_tensor(row['features'],dtype=l.w_projector.dtype));assert x.numel()==l.w_projector.shape[0];prior.append((x.detach().clone(),int(t)))
    assert len(prior)==6
    freq=collections.Counter(t for r in data[:2] for t in r['targets'] if t!=es);updates=[];lessons=[];state={};orig=sl._update_projector;old=l.learn
    def upd(weights,features,error,gain,**kw):
        assert weights is l.w_projector and torch.equal(features,state['read']);y=state['target'];prev=state['previous'];x=features;meta={};factor=1.
        if arm!='native':
            if y!=es:factor=1./freq[y]
            if arm=='frequency' and y==es and prev:x,applied=project_eos(features,prev[-1][0],alpha=1.,restore_current=True);meta={'applied':applied}
            if arm=='protected':
                # Preserve actual earlier anchor directions; bounded to avoid vanishing/exploding current update.
                refs=[v for v,t in prior+prev if t!=y];x,meta=span_direction(features,refs,alpha=1.,restore_current=True,cap=2.5,trust=True)
        before=weights[:,cols].detach().clone();r=orig(weights,x,error,float(gain)*factor if factor!=1 else gain,**kw);after=weights[:,cols].detach().clone()
        margins=[]
        for p,t in prior:
            ix=tokens.index(t);other=max((j for j in range(len(tokens)) if j!=ix),key=lambda j:float(p@before[:,j]));margins.append(dict(target=t,competitor=tokens[other],before=float(p@(before[:,ix]-before[:,other])),after=float(p@(after[:,ix]-after[:,other])),overlap=float(p.double()@features.double()),projected_overlap=float(p.double()@x.double())))
        updates.append(dict(wave=state['wave'],i=state['i'],pos=state['pos'],target=y,clock=clock(c),gain=float(gain),factor=factor,projection=meta,read_sha=sha(features),direction_sha=sha(x),change=float((after-before).norm()),anchor_margins=margins,actual_update_norm=float(r[1])));return r
    def learn(co,target,*args,**kw):
        y=int(target);state['target']=y;state['read']=l.decoder_input(l.last_features).detach().clone();n=len(updates);r=old(co,target,*args,**kw)
        if len(updates)==n+1 and r.get('loss_status')=='scored':state['previous'].append((state['read'].clone(),y))
        state.update(pos=state['pos']+1,target=None,read=None);return r
    for wave in range(1,waves+1):
        for j in ((0,1) if wave%2 else (1,0)):
            r=data[j];before=clock(c);s0=int(l.total_updates);n0=len(h.episodes);hist=[seal(observe(c,hf,x['text'])) for x in r['history']];assert validated(hist,clock(c)+1,c._id_to_token_raw)==tuple(x['text'] for x in r['history']);state.update(wave=wave,i=j,pos=0,previous=[],target=None,read=None)
            pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd
            try:z=o.train_wave_with_neuromodulator_reward([pair],100+wave,training_modules='spiking',query_preparation_mode='consistent',mesh_recovery_extra_windows=1)
            finally:l.learn=old;sl._update_projector=orig
            st=z['pair_training_statuses'][0];assert len(h.episodes)==n0 and st['module_updates'].get('hippocampus',0)==0 and z['hippocampal_episode_store_attempts']==0 and snapshot(h)[1]==version
            lessons.append(dict(wave=wave,i=j,source=r['source'],history=hist,before=before,after=clock(c),sll=int(l.total_updates)-s0,receipts=st['token_credit_receipts'],status=st['training_status'],module_updates=st['module_updates'],recovered=z.get('spiking_recovered_tokens'),eventless=z.get('spiking_eventless_tokens')))
        print('learn',arm,wave,clock(c),int(l.total_updates),flush=True)
    assert snapshot(h)[1]==version;return dict(lessons=lessons,updates=updates,projector_before=sha(initial),projector_after=sha(l.w_projector),delta_norm=float((l.w_projector-initial).norm()),prior_anchor_reads=[dict(target=t,sha=sha(v)) for v,t in prior])

def evaluate(a):
    seed=a.seed;arm=a.arm;o,c,base,arc,hf,owners,data,positions,writer_ticks=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;before=panel(o,c,hf,owners,data,positions,base,seed)
    prior=json.loads((a.role_prior/f'role_{seed}_recovery.json').read_text())['result'];want=[q for q in prior['queries'] if q['mode']=='frame_recovery_1'];assert len(want)==len(before)
    for x,y in zip(before,want):assert x['source']==y['source'] and x['decoder']==y['decoder'] and [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]
    print('baseline',seed,arm,[q['byte_complete'] for q in before],flush=True);b=clock(c);t=training(o,c,hf,data,base,arm,a.waves);tr_ticks=clock(c)-b;after=panel(o,c,hf,owners,data,positions,base,seed)
    print('after',seed,arm,[(q['context_kind'],q['decoder'],q['byte_complete']) for q in after],flush=True)
    controls=[]
    for x in base['cases']:
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
    return dict(seed=seed,arm=arm,base=base,owners=data,before=before,after=after,controls=controls,training=t,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=('native','frequency','protected'),required=True);p.add_argument('--waves',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'credit_{a.seed}_{a.arm}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
