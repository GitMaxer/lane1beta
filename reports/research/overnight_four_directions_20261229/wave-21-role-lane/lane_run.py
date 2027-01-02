"""Independent actual bank replays / consistent typed source cue / native protected plasticity."""
import argparse,collections,copy,inspect,json,textwrap
from pathlib import Path
import torch
from role_credit import setup,training
import role_credit as rc
from role_scope import RoleScope
from role_live import role_query
from probe import clock,sha,PIN
from source_lane import Lane,encode_frame
from actual import probe
from frame import forms,witness
from run import NAMES,HIST,DUMMY,NOVEL
from layout import raw
from receipt import classify
from ziwago.organism.trainer_handoff import runtime_source_sha256

def training_variant(o,c,hf,owners,data,base,mode,waves):
    h=c.life.hippo.episodic;idx=RoleScope(c,h,hf,owners);lane=Lane(c,mode);old=lane.install()
    f=training;s=textwrap.dedent(inspect.getsource(f));needle="pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd"
    assert s.count(needle)==1
    s=s.replace(needle,"wave21_lane.observe(wave21_idx,r['source'],hist,clock(c)+1);assert wave21_lane.frame is not None;"+needle)
    ns=dict(f.__globals__,wave21_lane=lane,wave21_idx=idx);exec(compile(s,'<wave21-native-teacher-cue>','exec'),ns)
    try:r=ns['training'](o,c,hf,data,base,'protected',waves)
    finally:c._language_token_components=old
    r.update(lane_observations=lane.observations,lane_physical=lane.records,source_mode=mode);assert len(lane.observations)==2*waves
    return r

def query_one(o,c,hf,owners,positions,src,hist,kind,eid,expected,opp,mode,idx=None,extra=1):
    h=c.life.hippo.episodic;v=c._id_to_token_raw;es=c.eos_token_id;idx=idx or RoleScope(c,h,hf,owners);lane=Lane(c,mode);old=lane.install();admit=idx.admit
    def observed(h,text,rows,onset,candidates,unconditional=False):
        # Distinct channel consumes actual prior observations and source bytes, not the admitted owner or answers.
        lane.observe(idx,text,rows,onset,unconditional);return admit(h,text,rows,onset,candidates,unconditional)
    idx.admit=observed
    try:q=role_query(o,c,h,hf,idx,src,hist,'position_lease','gap' if kind=='gap' else 'exact',expected[0] if expected else None,opp,max_tokens=3,expected=expected,position_rows=positions,unconditional=kind=='lexical',frame_reference=True,extra_windows=extra)
    finally:idx.admit=admit;c._language_token_components=old
    ids=q['decoder'];eos_ok=bool(ids and ids[-1]==es and es not in ids[:-1]);produced=raw(v,ids[:-1] if eos_ok else ids);exp=raw(v,expected[:-1]) if expected else None
    q.update(mode='frame_reference',source_mode=mode,expected_owner=eid,kind='lexical' if kind=='lexical' else 'known' if expected else 'negative',context_kind=kind,expected=expected,produced_bytes_hex=produced.hex(),expected_bytes_hex=exp.hex() if exp is not None else None,observed_eos=eos_ok,byte_complete=bool(exp is not None and produced==exp and eos_ok),lane_observations=lane.observations,lane_physical=lane.records)
    if eid is None:assert q['lease_owner'] is None and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
    else:assert q['lease_owner'] in (None,eid)
    q['provenance']=classify(q,collections.Counter(z['source'] for z in owners.values()))
    # The role input sum must actually reach the native transfer producing the observed motor vector.
    for d in q['distributions']:
        matches=[z for z in lane.records if z['position']==d['pos'] and z['prefix']==d['prefix'] and z['mixed_sha']==d['transmissions'][-1]['pre_sha']]
        assert matches,(kind,mode,d['pos'],len(lane.records),d['transmissions'][-1]['pre_sha'],[(z['position'],z['mixed_sha']) for z in lane.records])
    return q

def caseplan(c,base,owners,data,seed):
    plan=[];es=c.eos_token_id
    for r in data[:2]:
        for form in (0,1,2):plan.append((forms(tuple(r['declared_frame']))[form],[z['text'] for z in r['history']],'train_source' if form==0 else 'heldout_form',r['eid'],r['targets'],base['cases'][1-r['order']]['alternative'][0]))
    a,b,c0,d,e=NAMES[seed];h0=list(HIST[seed]);plan.extend([(forms(('help',a,d))[3],h0,'ambiguous_conflict',None,None,None),(forms(('follow',c0,a))[1],h0,'ambiguous_same_payload',None,None,None),(forms(('follow',a,b))[1],h0,'gap',None,None,None)])
    for i,x in enumerate(base['cases']):
        s='emit ordered literal '+x['word'];eid=next(k for k,u in owners.items() if u['source']==s);plan.append((s,[],'lexical',eid,x['alternative']+[es],base['cases'][1-i]['alternative'][0]))
    plan.extend([(forms(('follow',a,e))[0],h0,'unknown_role_filler',None,None,None),(f'{a} does not follow {b}',h0,'unrecognized_negation',None,None,None)])
    return plan

def same_source(q,r):
    aa=[x for x in q['events'] if x['phase']=='source'];bb=[x for x in r['events'] if x['phase']=='source'];return len(aa)==len(bb)==2 and all(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','mesh')) for x,y in zip(aa,bb)) and q['prep_stats']==r['prep_stats'] and json.loads(json.dumps(q['history'],ensure_ascii=False))==json.loads(json.dumps(r['history'],ensure_ascii=False))

def panel(o,c,hf,owners,data,positions,base,seed,modes,stage):
    h=c.life.hippo.episodic;idx=RoleScope(c,h,hf,owners);rows=[]
    for i,case in enumerate(caseplan(c,base,owners,data,seed)):
        group=[]
        for mode in modes:
            q=query_one(o,c,hf,owners,positions,*case,mode,idx);q.update(i=i,stage=stage);group.append(q)
        for q in group[1:]:assert same_source(group[0],q) and group[0]['lease_owner']==q['lease_owner']
        rows.extend(group);print('lane',seed,stage,i,case[2],[(q['source_mode'],q['decoder'],q['byte_complete']) for q in group],flush=True)
    return rows

def evaluate(a):
    seed=a.seed;mode=a.mode;o,c,base,arc,hf,owners,data,positions,writer_ticks=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;oldarchive=json.loads((a.credit_prior/f'credit_{seed}_protected.json').read_text())['result']
    modes=['off',mode] if mode!='off' else ['off'];before=panel(o,c,hf,owners,data,positions,base,seed,modes,'before')
    baseline=[q for q in before if q['source_mode']=='off' and q['i']<11];assert len(baseline)==len(oldarchive['before'])==11
    for x,y in zip(baseline,oldarchive['before']):assert x['source']==y['source'] and x['decoder']==y['decoder'] and [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]
    print('exact prior off replay',seed,mode,flush=True);b=clock(c);t=training_variant(o,c,hf,owners,data,base,mode,a.waves);tr_ticks=clock(c)-b
    print('training',seed,mode,tr_ticks,len(t['updates']),flush=True)
    modes=['off',mode,mode+'_reverse'] if mode!='off' else ['off','factor','canonical'];after=panel(o,c,hf,owners,data,positions,base,seed,modes,'after')
    if mode=='off':
        assert t['projector_after']==oldarchive['training']['projector_after']
        for x,y in zip([q for q in after if q['source_mode']=='off' and q['i']<11],oldarchive['after']):assert x['decoder']==y['decoder'] and [d['full_logit_sha'] for d in x['distributions']]==[d['full_logit_sha'] for d in y['distributions']]
    controls=[]
    for x in base['cases']:
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
    return dict(seed=seed,mode=mode,base=base,owners=data,before=before,after=after,controls=controls,training=t,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--credit-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=('off','canonical','factor'),required=True);p.add_argument('--waves',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'lane_{a.seed}_{a.mode}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
