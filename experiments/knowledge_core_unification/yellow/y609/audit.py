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
from experiments.knowledge_core_unification.yellow.y609.run import SEEDS,HISTORY,LL,CHECKPOINTS
from experiments.knowledge_core_unification.yellow.y609.policy import proposal,update,DIM
from experiments.knowledge_core_unification.yellow.y485.online import digest

def audit_panel(path,cal_path,lock_path,event_lock_path,theta,calibration=None):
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
    if d['admission']!='current_panel':assert not d['arms'] and tc==d['physical_ticks'] and d['preview_ticks']==0;o.update(committed=tc,speculative=0);return o,theta
    cur=d['current_scope'];assert eq(cur['resource'],prev) and cur['clock']==d['rest_clock'] and cur['weight']==d['weight'] and cur['rng']==d['rest_rng'] and cur['h_sha']==d['h_sha'];ssafe=safety(cur['resource']);l=begin(q,m,cur['clock'][0],p.budget,p.scale);s0=start(p,l.start_tick)
    cand=proposals(q,m,l,tt,ssafe);assert eq(cand,d['nominal_proposals']);pr0=predictor.predict(cur['resource']);pg=pr0['route'];pm=pr0['markov'];orig=g.facet_zone[cand[0]['requested'][0]];picks=dict(event=choose_event(pr0['event_marginal'],cand,ssafe),gibbs=rank(pg,cand,ssafe),markov=rank(pm,cand,ssafe),original=next((v for v in cand if v['zone']==orig),None),minimum_mass=min(cand,key=lambda v:(v['current_mass_units'],v['zone'])))
    picks={k:None if v is None else v['zone'] for k,v in picks.items()};assert picks==d['picks'] and d['prediction_sha']==digest(prediction_material(pr0)) and d['rank_seal']==digest([cur['root_sha'],cand,picks,prediction_material(pr0)]);o['picks']=picks
    u=float(np.random.default_rng(seed+100000+int(d['history_ticks'])).random())
    adaptive,record=proposal(cand,cur['resource'],predictor,pr0,theta,u);frozen,frozen_record=proposal(cand,cur['resource'],predictor,pr0,np.zeros(DIM),u)
    expected=dict(adaptive=adaptive,frozen=frozen,u=u,record=record,frozen_record=frozen_record,pre_theta_sha=digest(theta.tolist()),seal=digest([d['rank_seal'],adaptive,frozen,u,record,frozen_record,digest(theta.tolist())]))
    assert eq(expected,d['g_proposal'])
    sh=d['shadow'];assert sh['restored'] and sh['sha']==digest(sh['raw']);end,i,j=replay(sh['raw'],p,s0,cs,d['trees'],sh['scope'],cur['resource']);inv+=i;local+=j;ts+=1;assert not any(sh['raw']['receipt']['qualified']) and sh['raw']['actual_tonic_units']==0;active=tuple(sh['raw']['receipt']['frame']['active']);o['actual_route']=active
    for c in cand:
        z=c['zone'];a=d['arms'][str(z)];assert a['proposal_sha']==digest(c);row=dict(status=a['status'],zone=z,nominal_mass_units=c['current_mass_units']);o['arms'][str(z)]=row
        if z not in active:assert a['status']=='route_unavailable' and 'stock_probe' not in a;continue
        b=bind_actual(q,m,l,tt,ssafe,active,cur['owner_sha'],cur['root_sha'],c);cc,pp=b['codecs'],b['plan'];s=start(pp,l.start_tick);assert eq(asdict(pp),a['plan']) and b['sha']==a['built_sha']
        stock=a['stock_probe'];assert stock['restored'] and stock['sha']==digest(stock['raw']);ns,i,j=replay(stock['raw'],pp,s,cc,d['trees'],stock['scope'],cur['resource'],probe=True);inv+=i;local+=j;ts+=1
        pr=prepare(Scope(**stock['scope']),stock['raw']['stock_rows'],(z,),LL,SharedLimits(768,6144,0,'local'));assert eq(pr,a['prepared']);row['conditional_status']=pr['status']
        if pr['status']!='prepared_full_conditional':assert a['status']=='conditional_refused' and 'committed' not in a;continue
        n=pr['joint']['selected_units'];candidate=stock if n==0 else a['active_preview'];row['tonic_min']=n
        if n:assert candidate['restored'] and candidate['sha']==digest(candidate['raw']);ns,i,j=replay(candidate['raw'],pp,s,cc,d['trees'],candidate['scope'],cur['resource'],prepared=pr);inv+=i;local+=j;ts+=1
        else:assert a['active_preview'] is None
        qd=candidate['raw'];ok=bool(qd['receipt']['qualified'][z] and (n==0 or qd['joint_local_group']['verified']) and qd['actual_tonic_units']==n)
        if not ok:assert a['status']=='preview_refused' and 'committed' not in a;continue
        actual=a['committed'];assert a['status']=='qualified_actual' and digest(actual)==candidate['sha'];ns,i,j=replay(actual,pp,s,cc,d['trees'],stock['scope'],cur['resource'],prepared=pr if n else None,probe=n==0);inv+=i;local+=j;tc+=1
        out=append_current(q,m,l,b,actual['receipt'],dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,action_sha=actual['receipt']['decision']['sha']));values,seen=validate(q,m,out);err=float(np.max(abs(values[seen]-q.packet.h()[seen])));assert int(seen.sum())==a['observed'] and err==a['error'] and eq(out.spent,a['spent']) and a['tonic_units']==n;row.update(observed=a['observed'],error=err,spent=a['spent'],tonic_units=n)
    assert tc==d['physical_ticks'] and ts==d['preview_ticks'];o.update(committed=tc,speculative=ts,branch_inverse_checks=inv,actual_local_checks=local,policies={k:dict(zone=z,route_covered=z in active if z is not None else False,qualified_actual=z is not None and o['arms'][str(z)]['status']=='qualified_actual') for k,z in picks.items()})
    success=bool(o['arms'][str(adaptive)]['status']=='qualified_actual')
    theta2=update(theta,record,success);assert eq(d['g_feedback'],dict(success=success,selected_zone=adaptive,post_theta_sha=digest(theta2.tolist())))
    for k,z in [('adaptive',adaptive),('frozen_g',frozen)]:
        row=o['arms'][str(z)];o['policies'][k]=dict(zone=z,route_covered=z in active,qualified_actual=row['status']=='qualified_actual')
    o['theta_sha']=digest(theta2.tolist());return o,theta2

def audit(path,cal_path,lock_path,event_lock_path):
    raw=path.read_bytes();d=json.loads(raw);seed=d['seed'];assert d['status']=='complete' and seed in SEEDS
    hr=path.with_name(f'{seed}.history.jsonl').read_bytes();assert hashlib.sha256(hr).hexdigest()==d['history_sha'];assert len(hr.splitlines())==d['history_ticks']<=HISTORY
    actual_slots=tuple(p['slot'] for p in d['panels']);assert actual_slots==tuple(s for s in CHECKPOINTS if s<=d['history_ticks'])
    theta=np.zeros(DIM);out=[];committed=d['training_ticks']+8+d['history_ticks'];speculative=0
    # One immutable verified CAL reconstruction per owner audit; each panel independently resets and replays its exact actual history, and Predictor copies all learned/count initializers.
    calibration=calibrate(cal_path,json.loads(lock_path.read_text()))
    for p in d['panels']:
        f=path.parent/f"{seed}_t{p['slot']}"/f'{seed}.json';assert hashlib.sha256(f.read_bytes()).hexdigest()==p['raw_sha']
        prefix=f.with_name(f'{seed}.history.jsonl').read_bytes();assert prefix==b'\n'.join(hr.splitlines()[:p['slot']])+b'\n'
        r,theta=audit_panel(f,cal_path,lock_path,event_lock_path,theta,calibration);assert r['committed']-d['training_ticks']-8-p['slot']==p['committed'] and r['speculative']==p['speculative']
        committed+=p['committed'];speculative+=p['speculative'];out.append(r)
    assert digest(theta.tolist())==d['theta_sha'] and committed==d['physical_ticks'] and speculative==d['preview_ticks']
    return dict(seed=seed,raw_sha=hashlib.sha256(raw).hexdigest(),history_ticks=d['history_ticks'],committed=committed,speculative=speculative,planned=len(CHECKPOINTS),panels=out,theta_sha=d['theta_sha'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('cal',type=Path);p.add_argument('lock',type=Path);p.add_argument('event_lock',type=Path);a=p.parse_args();print(json.dumps(audit(a.raw,a.cal,a.lock,a.event_lock),indent=2))
