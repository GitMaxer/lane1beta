"""Independent controlled viability prediction and actual route replay."""
import json,sys
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import start,build
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y584.resources import verify_transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y594.predict import predict,choose_challenge
from experiments.knowledge_core_unification.yellow.y595.run import SEEDS,ARMS,WAIT
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory

def ch(v):return dict(tick=v['tick'],phase=v['phase'],atp=v['atp'],ado=v['ado'],global_ado=v['global_ado'])

def audit(path):
    b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in SEEDS and doc['status']=='complete' and len(doc['warmup'])==8 and len(doc['extra_prep'])==32
    seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
    assert doc['source']==name and doc['source_pin']==q.packet.source_pin and doc['h_sha']==q.packet.h_sha and q.width==512
    tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities'])
    g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.);assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan']) and p.budget==p.nominal
    pre0=doc['initial_resource'];base=doc['base_resource'];cfg=doc['phys_cfg'];assert eq(ch(base),doc['initial_chemistry']) and doc['rest_clock']==[pre0['tick']]*2 and doc['base_clock']==[base['tick']]*2
    raw=path.with_name(f'{seed}.wait.jsonl').read_bytes();assert sha256(raw).hexdigest()==doc['wait_sha'];rows=[json.loads(line) for line in raw.splitlines()];assert len(rows)==doc['wait_ticks']<=WAIT and doc['wait_limit']==WAIT;prev=base
    for r in rows:
        pre,post=r['pre'],r['post'];assert eq(pre,prev) and all(safety(ch(pre))) and choose_challenge(pre,cfg,g.demand) is None
        assert verify_transition(r['resource'],pre,dict(tick=post['tick'],scope='actual_source_free_wait'),r['frame']) and eq(r['resource']['post'],post) and pools(pre,post,r['dt'],cfg)==r['pool_error'];prev=post
    assert eq(prev,pre0);challenge=choose_challenge(pre0,cfg,g.demand) if all(safety(ch(pre0))) else None;assert eq(challenge,doc['challenge']);tc=doc['training_ticks']+40+len(rows);ts=0;out=dict(seed=seed,status='complete',raw_sha=sha256(b).hexdigest(),admission=doc['admission'],arms={},global_budget=p.budget,wait_ticks=len(rows),wait_stop=doc['wait_stop'],wait_sha=doc['wait_sha'])
    if challenge is None:
        expect='fixed_wait_no_eligible_actual_prior_load' if all(safety(ch(pre0))) else 'natural_safety_boundary_before_control';assert doc['admission']==doc['wait_stop']==expect and not doc['arms'] and (expect!='fixed_wait_no_eligible_actual_prior_load' or len(rows)==WAIT);assert (tc,ts)==(doc['physical_ticks'],doc['preview_ticks']);out.update(committed=tc,speculative=ts);return out
    assert doc['wait_stop']=='first_actual_eligible_prior_load'
    z=challenge['zone'];pre=doc['challenge_resource'];assert pre['ado'][z]==challenge['imposed_ado'] and all(pre['ado'][a]==pre0['ado'][a] for a in range(4) if a!=z) and all(eq(pre[k],pre0[k]) for k in pre if k not in ('ado','sha'));assert eq(ch(pre),doc['challenge_chemistry'])
    pr=predict(pre,cfg);assert eq(pr,doc['prediction']) and all(pr['pre_safe']) and pr['definitely_local_blocked'][z];safe=tuple(pr['conservative_safe'])
    l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);witness=solve_current(q,m,l,tt,safe);assert eq(witness,doc['witness']);dg=doc['diagnostic'];rr=dg['resource'];post=rr['post'];assert verify_transition(rr,pre,dict(tick=post['tick'],scope='actual_no_drive_diagnostic'),dg['frame']) and eq(ch(post),dg['actual_chemistry']);err=pools(pre,post,dg['dt'],cfg);assert err==dg['pool_error'] and post['ado'][z]>.75 and not safety(ch(post))[z]
    pe=max(max(abs(a-b) for a,b in zip(pr['predicted_local_ado'],post['ado'])),max(abs(a-b) for a,b in zip(pr['predicted_local_atp'],post['atp'])));assert pe<=4e-15;tc+=1
    out.update(blocked_zone=z,initial_ado=pre0['ado'][z],imposed_ado=pre['ado'][z],predicted_ado=pr['predicted_local_ado'][z],actual_ado=post['ado'][z],max_prediction_error=pe,frontier_status=witness['result']['status'],actual_pre_safe=True,actual_current_unsafe=True)
    roots=[]
    for label in ARMS:
        a=doc['arms'][label];o=dict(status=a['status']);out['arms'][label]=o
        if label!='frozen_stock' and witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):assert a['status']==witness['result']['status'];continue
        root=a['root'];roots.append(digest(root));assert root['clock']==doc['rest_clock'] and root['rng']==doc['rest_rng'] and eq(root['chemistry'],doc['challenge_chemistry']) and root['sha']==dg['owner'];v=a['continuation'];mode='sham' if label=='predicted_sham' else 'correct';assert v['mode']==mode and v['start']==root['clock'] and v['baseline']==root['sha']
        if label=='frozen_stock':
            end,x=audit_segment(doc,cs,p,mode,v,start(p,l.start_tick));future=[r['receipt'] for r in v['records']];ll=append_epoch(q,m,l,g,p,future) if future else l;values,seen=validate(q,m,ll);spent=ll.spent
        else:
            dd=detached_plan(q,m,l,tt,safe,witness);cc,pp=dd['codecs'],dd['plan'];end,x=audit_segment(doc,cc,pp,mode,v,start(pp,l.start_tick));future=[r['receipt'] for r in v['records']]
            if mode=='correct':ll=replay_residual(q,m,l.start_tick,l.budget,l.scale,[],tt,safe,witness,future) if future else l;values,seen=validate(q,m,ll);spent=ll.spent
            else:
                h=q.packet.h();values=np.zeros_like(h);seen=np.zeros(h.shape,bool);g1=witness['result']['selected'];pos={(a,j+k):(i,k) for i,(a,j) in enumerate(zip(g1['facet_zone'],g1['facet_offset'],strict=True)) for k in range(4)}
                for ar in future:
                    for az,j in enumerate(ar['decision']['batches']):
                        if j is None or not ar['qualified'][az]:continue
                        bb=pp.batches[az][j]
                        for k,kb in zip(bb.positions,bb.branches,strict=True):i,jj=pos[az,k];assert not seen[i,jj];seen[i,jj]=True;values[i,jj]=ar['readback'][az][kb]/pp.scale
                spent=end.spent
        err=float(np.max(abs(values-q.packet.h())));ok=np.array_equal(seen,q.packet.h()>0) and err<=1e-4;assert unpair(spent)<=unpair(p.budget) and eq(spent,a['spent']) and err==a['error'] and int(seen.sum())==a['observed'] and a['ticks']==v['route_ticks'] and a['status']==('qualified_support_assisted' if ok and mode=='correct' else 'refused')
        tc+=x['committed'];ts+=x['speculative'];o.update(x,observed=a['observed'],required=a['required'],error=err,ticks=a['ticks'],spent=a['spent'])
    assert len(set(roots))==1 and (tc,ts)==(doc['physical_ticks'],doc['preview_ticks']);out.update(committed=tc,speculative=ts,matched_root=True);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
