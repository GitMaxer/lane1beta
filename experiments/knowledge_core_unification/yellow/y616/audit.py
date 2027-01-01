"""Independent history/rank and actual current phase receipt audit."""
import argparse,json,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,SharedLimits,prepare
from experiments.knowledge_core_unification.yellow.y584.resources import verify_transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y590.plan import append_current
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y605.score import EVENT_LOCK
from experiments.knowledge_core_unification.yellow.y606.event_rank import Predictor,choose_event,prediction_material
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,label
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from experiments.knowledge_core_unification.yellow.y601.rank import rank
from experiments.knowledge_core_unification.yellow.y602.bind import proposals,bind_actual
from experiments.knowledge_core_unification.yellow.y616.run import SEEDS,HISTORY,LL,CHECKPOINTS
from experiments.knowledge_core_unification.yellow.y616.protocol import shortlist,order
from experiments.knowledge_core_unification.yellow.y485.online import unpair
from experiments.knowledge_core_unification.yellow.y485.online import digest

def audit_panel(path,cal_path,lock_path,event_lock_path,calibration=None):
    raw=path.read_bytes();d=json.loads(raw);assert d['status']=='complete' and d['seed'] in SEEDS and d['cal_seal']==LOCK and d['event_cal_seal']==EVENT_LOCK
    seal,rw,rb,ew,eb=calibrate(cal_path,json.loads(lock_path.read_text())) if calibration is None else calibration
    assert digest(seal)==digest(json.loads(event_lock_path.read_text())) and seal['seal']==EVENT_LOCK;predictor=Predictor(rw,rb,ew)
    seed=d['seed'];world0=world(seed+20000,12);m=Memory.acquire(world0.body,('sense',),width=512,seed=seed);name=sorted(world0.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert q.packet.source_pin==d['source_pin'] and q.packet.h_sha==d['h_sha']
    tt=[tree(t) for t in d['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(d['capacities'])
    g=choose(q.packet.h()>0,caps,safety(d['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.);assert eq(asdict(g),d['geometry']) and eq(asdict(p),d['plan'])
    hr=path.with_name(f'{seed}.history.jsonl').read_bytes();assert hashlib.sha256(hr).hexdigest()==d['history_sha'];rows=[json.loads(line) for line in hr.splitlines()];assert len(rows)==d['history_ticks']<=HISTORY;prev=d['initial_resource'];cfg=d['phys_cfg'];tc=d['training_ticks']+8;ts=0;inv=0;local=0
    for r in rows:
        pre,post=r['pre'],r['post'];assert eq(pre,prev) and all(safety(pre));pr0=predictor.predict(pre);assert digest(prediction_material(pr0))==r['prediction_sha']
        assert verify_transition(r['resource'],pre,dict(tick=post['tick'],scope='actual_source_free_history'),r['frame']) and eq(r['resource']['post'],post) and pools(pre,post,r['dt'],cfg)==r['pool_error'];ev=events(r['frame'],r['frame']['tick'],4,2);predictor.advance(pr0,r['frame']['active'],ev);prev=post;tc+=1
    o=dict(seed=seed,status=d['status'],admission=d['admission'],raw_sha=hashlib.sha256(raw).hexdigest(),history_sha=d['history_sha'],history_ticks=len(rows),arms={})
    if d['admission']!='current_panel':assert not d['arms'] and tc==d['physical_ticks'] and d['preview_ticks']==0;o.update(committed=tc,speculative=0);return o
    cur=d['current_scope'];assert eq(cur['resource'],prev) and cur['clock']==d['rest_clock'] and cur['weight']==d['weight'] and cur['rng']==d['rest_rng'] and cur['h_sha']==d['h_sha'];ssafe=safety(cur['resource']);l=begin(q,m,cur['clock'][0],p.budget,p.scale);s0=start(p,l.start_tick)
    cand=proposals(q,m,l,tt,ssafe);assert eq(cand,d['nominal_proposals']);pr0=predictor.predict(cur['resource']);nominees=shortlist(cand,pr0['markov']);arm_order=order(seed,d['history_ticks'])
    assert d['nominees']==[c['zone'] for c in nominees] and list(arm_order)==d['arm_order'] and d['prediction_sha']==digest(prediction_material(pr0)) and d['rank_seal']==digest([cur['root_sha'],cand,nominees,prediction_material(pr0),arm_order])
    o['nominees']=d['nominees']
    for label in arm_order:
        a=d['arms'][label];assert a['rollback_exact'];ns0=nominees[:1 if label=='single' else 2];assert a['nominees']==[c['zone'] for c in ns0]
        counter=dict(shadow=0,stock_probe=0,active_preview=0,committed=0)
        def check(v,phase,pp,st,cc,prep=None,probe=False):
            nonlocal inv,local
            assert v['restored'] and v['sha']==digest(v['raw']);sc=v['scope'];assert sc['owner_sha']==cur['owner_sha'] and sc['root_sha']==cur['root_sha'] and sc['tick']==l.next_tick
            ns,i,j=replay(v['raw'],pp,st,cc,d['trees'],sc,cur['resource'],prepared=prep,probe=probe);inv+=i;local+=j;counter[phase]+=1;return ns
        sh=a['shadow'];check(sh,'shadow',p,s0,cs);assert not any(sh['raw']['receipt']['qualified']) and sh['raw']['actual_tonic_units']==0
        active=tuple(sh['raw']['receipt']['frame']['active']);selected=(p,s0,cs,sh,None,None,None)
        for i,c in enumerate(ns0):
            assert i<len(a['candidates']);r=a['candidates'][i];z=c['zone'];assert r['zone']==z and r['proposal_sha']==digest(c)
            if z not in active:assert r['status']=='route_unavailable' and 'stock_probe' not in r;continue
            b=bind_actual(q,m,l,tt,ssafe,active,cur['owner_sha'],cur['root_sha'],c);cc,pp=b['codecs'],b['plan'];st=start(pp,l.start_tick);assert eq(asdict(pp),r['plan']) and r['built_sha']==b['sha']
            stock=r['stock_probe'];check(stock,'stock_probe',pp,st,cc,probe=True);pr=prepare(Scope(**stock['scope']),stock['raw']['stock_rows'],(z,),LL,SharedLimits(768,6144,0,'local'));assert eq(pr,r['prepared'])
            if pr['status']!='prepared_full_conditional':assert r['status']=='conditional_refused';continue
            n=pr['joint']['selected_units'];candidate=stock if n==0 else r['active_preview']
            if n:check(candidate,'active_preview',pp,st,cc,prep=pr)
            else:assert r['active_preview'] is None
            raw=candidate['raw'];ok=bool(raw['receipt']['qualified'][z] and (n==0 or raw['joint_local_group']['verified']) and raw['actual_tonic_units']==n)
            assert r['status']==('preview_qualified' if ok else 'preview_refused')
            if ok:
                selected=(pp,st,cc,candidate,pr if n else None,b,n);assert i==len(a['candidates'])-1;break
        else:assert len(a['candidates'])==len(ns0)
        pp,st,cc,candidate,pr,b,n=selected;actual=a['actual'];assert digest(actual)==candidate['sha']==a['selected_preview_sha']
        end,i,j=replay(actual,pp,st,cc,d['trees'],candidate['scope'],cur['resource'],prepared=pr,probe=b is not None and n==0);inv+=i;local+=j;counter['committed']+=1
        if b is None:assert a['status']=='actual_no_drive_refusal' and a['selected'] is None and not any(actual['receipt']['qualified']) and actual['actual_tonic_units']==0 and unpair(end.spent)==0 and a['observed']==a['tonic_units']==0 and a['spent']==[0,1]
        else:
            assert a['status']=='qualified_actual' and a['selected']==tuple(actual['receipt']['decision']['subset'])[0]
            out=append_current(q,m,l,b,actual['receipt'],dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,action_sha=actual['receipt']['decision']['sha']));values,seen=validate(q,m,out);err=float(np.max(abs(values[seen]-q.packet.h()[seen])));assert int(seen.sum())==a['observed'] and err==a['error'] and eq(out.spent,a['spent']) and a['tonic_units']==n
        assert eq(counter,a['counts']);tc+=counter['committed'];ts+=counter['shadow']+counter['stock_probe']+counter['active_preview']
        o['arms'][label]=dict(status=a['status'],selected=a['selected'],observed=a['observed'],tonic_units=a['tonic_units'],spent=a['spent'],speculative=sum(counter[k] for k in ('shadow','stock_probe','active_preview')),candidate_attempts=len(a['candidates']),physical_stock_probes=counter['stock_probe'])
    A=d['arms']['single'];B=d['arms']['double'];assert A['shadow']['sha']==B['shadow']['sha'] and digest(A['candidates'][0])==digest(B['candidates'][0])
    if A['status']=='qualified_actual' or B['status']=='actual_no_drive_refusal':assert digest(A['actual'])==digest(B['actual']) and A['status']==B['status']
    elif B['status']=='qualified_actual':assert A['status']=='actual_no_drive_refusal' and len(nominees)==2 and B['selected']==nominees[1]['zone']
    comp=dict(primary_exact=True,shared_actual_exact=digest(A['actual'])==digest(B['actual']),alternative_success=A['status']=='actual_no_drive_refusal' and B['status']=='qualified_actual');assert eq(comp,d['comparison'])
    assert tc==d['physical_ticks'] and ts==d['preview_ticks'];o.update(committed=tc,speculative=ts,branch_inverse_checks=inv,actual_local_checks=local,comparison=comp);return o

def audit(path,cal_path,lock_path,event_lock_path):
    raw=path.read_bytes();d=json.loads(raw);seed=d['seed'];assert d['status']=='complete' and seed in SEEDS
    hr=path.with_name(f'{seed}.history.jsonl').read_bytes();assert hashlib.sha256(hr).hexdigest()==d['history_sha'];assert len(hr.splitlines())==d['history_ticks']<=HISTORY
    actual_slots=tuple(p['slot'] for p in d['panels']);assert actual_slots==tuple(s for s in CHECKPOINTS if s<=d['history_ticks'])
    out=[];committed=d['training_ticks']+8+d['history_ticks'];speculative=0
    # One immutable verified CAL reconstruction per owner audit; each panel independently resets and replays its exact actual history, and Predictor copies all learned/count initializers.
    calibration=calibrate(cal_path,json.loads(lock_path.read_text()))
    for p in d['panels']:
        f=path.parent/f"{seed}_t{p['slot']}"/f'{seed}.json';assert hashlib.sha256(f.read_bytes()).hexdigest()==p['raw_sha']
        prefix=f.with_name(f'{seed}.history.jsonl').read_bytes();assert prefix==b'\n'.join(hr.splitlines()[:p['slot']])+b'\n'
        r=audit_panel(f,cal_path,lock_path,event_lock_path,calibration);assert r['committed']-d['training_ticks']-8-p['slot']==p['committed'] and r['speculative']==p['speculative']
        committed+=p['committed'];speculative+=p['speculative'];out.append(r)
    assert committed==d['physical_ticks'] and speculative==d['preview_ticks']
    return dict(seed=seed,raw_sha=hashlib.sha256(raw).hexdigest(),history_ticks=d['history_ticks'],committed=committed,speculative=speculative,planned=len(CHECKPOINTS),panels=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('cal',type=Path);p.add_argument('lock',type=Path);p.add_argument('event_lock',type=Path);a=p.parse_args();print(json.dumps(audit(a.raw,a.cal,a.lock,a.event_lock),indent=2))
