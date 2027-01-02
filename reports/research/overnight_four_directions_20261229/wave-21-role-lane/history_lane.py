"""Same literal source under actual independently observed contrary role histories."""
import argparse,collections,copy,inspect,json,textwrap
from pathlib import Path
import torch
import history_run as hr
from history_role import HistoryRoleScope
from role_credit import training
from source_lane import Lane
from lane_run import query_one,same_source
from actual import probe
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def history_setup(a,seed,event_mode):
    s=textwrap.dedent(inspect.getsource(hr.evaluate));needle='training_ticks=clock(c)-start;literal=ScopedLedger';assert s.count(needle)==1
    at=s.index(needle);s=s[:at]+"return o,c,base,hf,owners,data,positions,clock(c)-start\n";ns=dict(hr.evaluate.__globals__);exec(compile(s,'<wave21-actual-history-bank-replay>','exec'),ns)
    o,c,base,hf,owners,data,positions,w=ns['evaluate'](a,seed,event_mode)
    f=a.role_prior/(f'history_{seed}_public.json' if event_mode else f'history_{seed}.json');arc=json.loads(f.read_text())['result']
    assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==arc['base'] and json.loads(json.dumps(data,ensure_ascii=False,allow_nan=False))==arc['owners'] and clock(c)==arc['training_ticks']
    return o,c,base,hf,owners,data,positions,w,arc

def history_train(o,c,hf,owners,data,base,mode,waves):
    h=c.life.hippo.episodic;idx=HistoryRoleScope(c,h,hf,owners,event_mode=False);lane=Lane(c,mode);old=lane.install()
    f=training;s=textwrap.dedent(inspect.getsource(f));needle="pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd";assert s.count(needle)==1
    s=s.replace(needle,"wave21_lane.observe(wave21_idx,r['source'],hist,clock(c)+1);assert wave21_lane.frame is not None;"+needle)
    ns=dict(f.__globals__,wave21_lane=lane,wave21_idx=idx);exec(compile(s,'<wave21-history-teacher-cue>','exec'),ns)
    try:r=ns['training'](o,c,hf,data,base,'protected',waves)
    finally:c._language_token_components=old
    r.update(lane_observations=lane.observations,lane_physical=lane.records,source_mode=mode);assert len(lane.observations)==2*waves
    return r

def caseplan(base,owners,data,arc):
    first={r['eid'] for r in data[:2]};plan=[]
    negatives={'missing_role','duplicate_role','wrong_participant','text_witness_conflict','unobserved_event_order','gap','ambiguous_conflict_alias','ambiguous_same_payload_alias'}
    for q in arc['queries']:
        if q['mode']!='witness_reference':continue
        eid=q['expected_owner'];kind=q['context_kind'];exp=q['expected'];src=q['source'];hist=[z['text'] for z in q['history']]
        if eid not in first and kind not in negatives and kind!='lexical':continue
        if exp:
            j=next(j for j,x in enumerate(base['cases']) if x['alternative']+[50256]==exp);opp=base['cases'][1-j]['alternative'][0]
        else:opp=None
        # Query labels only evaluate decisions; lane reads native observed source/history without this tuple.
        plan.append(((src,hist,kind,eid,exp,opp),q))
    return plan

def panel(o,c,hf,owners,data,positions,base,arc,modes,stage,event_mode,extra,small=False):
    h=c.life.hippo.episodic;idx=HistoryRoleScope(c,h,hf,owners,event_mode=event_mode);rows=[]
    for i,(case,prior) in enumerate(caseplan(base,owners,data,arc)):
        kind=case[2]
        if small and kind not in ('same_text','passive_alias','lexical','text_witness_conflict','gap','ambiguous_conflict_alias','ambiguous_same_payload_alias'):continue
        group=[]
        for mode in modes:
            if mode=='bag' and kind!='same_text':continue
            if mode.endswith('_reverse') and kind not in ('same_text','passive_alias'):continue
            q=query_one(o,c,hf,owners,positions,*case,mode,idx,extra=extra);q.update(i=i,stage=stage);group.append(q)
        for q in group[1:]:assert same_source(group[0],q) and group[0]['lease_owner']==q['lease_owner']
        if stage=='before' and extra==0:
            off=group[0];assert off['source_mode']=='off' and same_source(off,prior) and off['decoder']==prior['decoder'] and [d['full_logit_sha'] for d in off['distributions']]==[d['full_logit_sha'] for d in prior['distributions']],(arc['seed'],kind,same_source(off,prior),off['decoder'],prior['decoder'],off['prep_stats'],prior['prep_stats'])
        rows.extend(group);print('history lane',arc['seed'],stage,i,kind,[(q['source_mode'],q['decoder'],q['byte_complete']) for q in group],flush=True)
    return rows

def evaluate(a):
    seed=a.seed;event_mode=a.public_events;assert not (event_mode and a.train_mode!='none');o,c,base,hf,owners,data,positions,writer_ticks,arc=history_setup(a,seed,event_mode);h=c.life.hippo.episodic;l=c.spiking_language_loop;w0=sha(l.w_projector);s0=int(l.total_updates)
    modes=['off','factor','canonical','bag','factor_reverse'] if a.train_mode=='none' else ['off','factor']
    before0=panel(o,c,hf,owners,data,positions,base,arc,modes,'before',event_mode,0,small=a.train_mode!='none');before=before0;after=[];t=None;tr_ticks=0;controls=[]
    if a.train_mode!='none':before=panel(o,c,hf,owners,data,positions,base,arc,modes,'before_cap1',event_mode,1,small=True)
    if a.train_mode!='none':
        b=clock(c);t=history_train(o,c,hf,owners,data,base,a.train_mode,a.waves);tr_ticks=clock(c)-b
        after=panel(o,c,hf,owners,data,positions,base,arc,['off','factor','factor_reverse'],'after',event_mode,1,small=True)
        for x in base['cases']:
            for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5))
    else:assert sha(l.w_projector)==w0 and int(l.total_updates)==s0
    return dict(seed=seed,event_mode=event_mode,train_mode=a.train_mode,base=base,owners=data,before=before,baseline_zero=before0 if a.train_mode!='none' else [],after=after,controls=controls,training=t,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls+(before0 if a.train_mode!='none' else [])),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls)+(len(before0) if a.train_mode!='none' else 0)+(2*len(data)+sum(len(q['history']) for q in before+after) if event_mode else 0),teacher_calls=base['teacher_calls'],writer_ticks=writer_ticks,role_training_ticks=tr_ticks,same_final_text=arc['same_final_text'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--role-prior',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--public-events',action='store_true');p.add_argument('--train-mode',choices=('none','off','factor'),default='none');p.add_argument('--waves',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);r=evaluate(a);(a.dir/f'history_lane_{a.seed}_{a.train_mode}{"_public" if a.public_events else ""}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
