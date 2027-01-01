"""Independent actual native observation and conditional source route audit."""
import json,sys
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment
from experiments.knowledge_core_unification.yellow.y589.audit_joint import residual_audit
from experiments.knowledge_core_unification.yellow.y589.audit import causal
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
from experiments.knowledge_core_unification.yellow.y591.phys import pools,classify,thresholds,observed_envelope
from experiments.knowledge_core_unification.yellow.y591.run import SEEDS,HORIZON,ARMS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory

def ch(v):return dict(tick=v['tick'],phase=v['phase'],atp=v['atp'],ado=v['ado'],global_ado=v['global_ado'])

def audit(path):
    b=path.read_bytes();doc=json.loads(b);assert doc['seed'] in SEEDS and doc['status']=='complete' and doc['horizon']==HORIZON and doc['tick_units']==768 and doc['cumulative_units']==6144 and doc['initial_weight']==doc['weight']
    seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
    assert doc['source']==name and doc['source_pin']==q.packet.source_pin and doc['h_sha']==q.packet.h_sha and q.width==512
    tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities']) and len(doc['warmup'])==8
    g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.)
    assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan']) and p.budget==p.nominal
    jb=path.with_name(f'{seed}.natural.jsonl').read_bytes();assert sha256(jb).hexdigest()==doc['observation_sha'];rows=[json.loads(s) for s in jb.splitlines()];assert len(rows)==doc['observation_ticks']<=HORIZON
    cfg=doc['phys_cfg'];assert eq(thresholds(cfg),doc['thresholds']);prev=None;maxerr=0.;minatp=[1.]*4;maxado=[0.]*4;maxload=[0.]*4;sumload=[0.]*4;zone_active=[0]*4
    for i,r in enumerate(rows):
        pre,post=r['pre'],r['post'];assert pre['tick']==doc['initial_clock'][0]+i and post['tick']==pre['tick']+1
        if prev is None:assert eq(ch(pre),doc['initial_chemistry'])
        else:assert eq(pre,prev)
        assert classify(ch(pre),g.demand)=='continue';scope=dict(tick=post['tick'],scope='observational_stock_no_intervention');assert verify_transition(r['resource'],pre,scope,r['frame']) and eq(r['resource']['post'],post)
        err=pools(pre,post,r['dt'],cfg);assert err==r['pool_error'];maxerr=max(maxerr,err);status=classify(ch(post),g.demand);assert status==r['classification']
        if i<len(rows)-1:assert status=='continue'
        for z in range(4):
            minatp[z]=min(minatp[z],pre['atp'][z],post['atp'][z]);maxado[z]=max(maxado[z],pre['ado'][z],post['ado'][z]);maxload[z]=max(maxload[z],post['effective_load'][z]);sumload[z]+=post['effective_load'][z];zone_active[z]+=z in r['frame']['active']
        prev=post
    assert maxerr==doc['max_pool_error'] and eq(ch(prev),doc['rest_chemistry']) and doc['rest_clock']==[prev['tick']]*2
    stop=doc['observation_stop'];assert stop==(rows[-1]['classification'] if rows[-1]['classification']!='continue' else 'horizon_no_eligible_crossing') and (stop!='horizon_no_eligible_crossing' or len(rows)==HORIZON)
    envelope=observed_envelope(doc['initial_chemistry'],maxload,len(rows),cfg);assert all(x>=y-1e-12 for x,y in zip(minatp,envelope['atp_lower'])) and all(x<=y+1e-12 for x,y in zip(maxado,envelope['ado_upper']))
    out=dict(awake_observed_envelope=envelope,seed=seed,status='complete',raw_sha=sha256(b).hexdigest(),observation_sha=doc['observation_sha'],observation_ticks=len(rows),observation_stop=stop,max_pool_error=maxerr,minimum_atp=minatp,maximum_ado=maxado,maximum_effective_load=maxload,sum_effective_load=sumload,active_zone_ticks=zone_active,final_chemistry=doc['rest_chemistry'],global_budget=p.budget,arms={});tc=doc['training_ticks']+8+len(rows);ts=0
    if stop=='natural_needed_zone_block':
        safe=safety(doc['rest_chemistry']);l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);witness=solve_current(q,m,l,tt,safe);assert eq(witness,doc['witness']);pins=[]
        for label in ARMS:
            a=doc['arms'][label];root=a['root'];pins.append(digest(root));assert root['clock']==doc['rest_clock'] and root['rng']==doc['rest_rng'] and eq(root['chemistry'],doc['rest_chemistry']);o=dict(status=a['status']);out['arms'][label]=o
            if label!='frozen_stock' and witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):assert a['status']==witness['result']['status'];continue
            v=a['continuation'];mode='sham' if label=='frontier_sham' else 'correct';assert v['mode']==mode and v['start']==root['clock'] and v['baseline']==root['sha']
            if label=='frozen_stock':
                end,x=audit_segment(doc,cs,p,mode,v,start(p,l.start_tick));future=[r['receipt'] for r in v['records']];ll=append_epoch(q,m,l,g,p,future) if future else l;values,seen=validate(q,m,ll);spent=ll.spent
            else:
                dd=detached_plan(q,m,l,tt,safe,witness);cc,pp=dd['codecs'],dd['plan']
                if label=='frontier_stock':end,x=audit_segment(doc,cc,pp,mode,v,start(pp,l.start_tick))
                else:x=residual_audit(dict(doc,frozen_weight_sha=doc['weight']),q,m,cc,pp,mode,v,root,l,witness);o['causal']=causal(v)
                future=[r['receipt'] for r in v['records']]
                if mode=='correct':ll=replay_residual(q,m,l.start_tick,l.budget,l.scale,[],tt,safe,witness,future) if future else l;values,seen=validate(q,m,ll);spent=ll.spent
                else:
                    h=q.packet.h();values=np.zeros_like(h);seen=np.zeros(h.shape,bool);g1=witness['result']['selected'];pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(g1['facet_zone'],g1['facet_offset'],strict=True)) for k in range(4)}
                    for ar in future:
                        for z,j in enumerate(ar['decision']['batches']):
                            if j is None or not ar['qualified'][z]:continue
                            bb=pp.batches[z][j]
                            for k,kb in zip(bb.positions,bb.branches,strict=True):i,jj=pos[z,k];assert not seen[i,jj];seen[i,jj]=True;values[i,jj]=ar['readback'][z][kb]/pp.scale
                    spent=v['spent']
            err=float(np.max(abs(values-q.packet.h())));ok=np.array_equal(seen,q.packet.h()>0) and err<=1e-4;assert unpair(spent)<=unpair(p.budget) and eq(spent,a['spent']) and err==a['error'] and int(seen.sum())==a['observed'] and a['ticks']==v['route_ticks'] and a['tonic_units']==v.get('tonic_spent_units',0) and a['status']==('qualified_support_assisted' if ok and mode=='correct' else 'refused')
            tc+=x['committed'];ts+=x['speculative'];o.update(x,observed=a['observed'],required=a['required'],error=err,ticks=a['ticks'],spent=a['spent'])
        assert len(set(pins))==1
    else:assert not doc['arms']
    assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
