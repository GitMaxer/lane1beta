"""Independent physical and alternate residual archive audit, raw stays local."""
import json,sys
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment,raw
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import start,build
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,remaining,validate
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y564.test_frontier import oracle,objective,preference
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair,pair
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y585.run import SEEDS,ARMS

def audit(path):
    b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete' and doc['seed'] in SEEDS
    seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
    assert doc['source']==name and doc['source_pin']==q.packet.source_pin and doc['h_sha']==q.packet.h_sha and q.width==512
    tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities']) and len(doc['warmup'])==8
    g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.)
    assert eq(asdict(g),doc['geometry']) and eq(asdict(p),doc['plan']) and p.budget==p.nominal
    out=dict(seed=seed,status='complete',raw_sha=sha256(b).hexdigest(),arms={},global_budget=p.budget);tc=doc['training_ticks']+8;ts=0;prefix_signatures=[];root_pins=[]
    for label in ARMS:
        a=doc['arms'][label];s=start(p,doc['rest_clock'][0]);l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);rs=[];prefix_native=[];ct=st=inv=0
        for v in a['prefix']['steps']:
            s,x=audit_segment(doc,cs,p,'correct',v,s);ct+=x['committed'];st+=x['speculative'];inv+=x['inverse_checks'];rs.extend(r['receipt'] for r in v['records']);prefix_native.extend(raw(r) for r in v['records'])
        prefix_signatures.append((digest(prefix_native),a['prefix']['end_rng'],a['prefix']['end_clock'],a['prefix']['end_sha']))
        assert a['prefix']['end_clock']==[s.next_tick-1]*2 and ct==len(rs)<=4
        o=dict(status=a['status'],prefix_ticks=ct,prefix_speculative=st,prefix_inverse_checks=inv);out['arms'][label]=o;tc+=ct;ts+=st
        if not rs:assert a['status']=='prefix_no_ticks';continue
        ll=append_epoch(q,m,l,g,p,rs);vv,seen=validate(q,m,ll);assert eq(asdict(ll),a['prefix']['ledger']) and int(seen.sum())==a['prefix']['observed'];o['prefix_observed']=int(seen.sum())
        pending=(q.packet.h()>0)&~seen
        if not seen.any() or not pending.any() or s.status!='running':assert a['status']=='prefix_admission_refused';continue
        if len(rs)>1:assert not validate(q,m,append_epoch(q,m,l,g,p,rs[:-1]))[1].any()
        block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));root=a['root'];ch=root['chemistry'];safe=safety(ch)
        assert root['blocked']==block and root['clock']==a['prefix']['end_clock'] and root['rng']==a['prefix']['end_rng']
        if label=='unperturbed':assert all(safe) and root['sha']==a['prefix']['end_sha'];base_ch=ch
        else:
            assert safe==tuple(i!=block for i in range(4)) and ch['atp'][block]==.20 and ch['ado'][block]==.80
            for k in ('tick','global_ado','phase'):assert ch[k]==base_ch[k]
            for k in ('atp','ado'):assert all(ch[k][z]==base_ch[k][z] for z in range(4) if z!=block)
            root_pins.append((root['sha'],root['rng'],root['clock'],digest(ch)))
        if label=='unperturbed':cc,pp=cs,p;mapping=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset)
        elif label=='baseline_remap':
            rr=remaining(q,m,ll,caps,safe)
            if rr['status']!='mapped_residual':assert a['status']==rr['status'];continue
            gg=rr['geometry'];mapping=dict(facet_zone=gg.facet_zone,facet_offset=gg.facet_offset)
            try:cc,pp=build_residual(q,m,ll,gg,tt)
            except ValueError:assert a['status']=='remaining_dose_refusal';continue
            s=start(pp,ll.next_tick-1)
        else:
            witness=solve_current(q,m,ll,tt,safe);assert eq(witness,a['witness']);r=witness['result'];o['frontier_status']=r['status'];o['frontier_points']=len(r['frontier'])
            if r['frontier_complete']:
                gs=tuple(tuple(v[2] for v in valid(t)) for t in tt);expect=oracle(q.packet.h(),seen,gs,safe,l.scale,2)
                assert {objective(c):preference(c) for c in r['frontier']}==expect
            if r['status'] not in ('baseline_feasible','alternate_detached_feasible'):assert a['status']==r['status'];continue
            d=detached_plan(q,m,ll,tt,safe,witness);cc,pp=d['codecs'],d['plan'];c=r['selected'];mapping=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);s=start(pp,ll.next_tick-1)
            o['frontier_nominal']=pp.nominal;o['baseline_mass_units']=r['baseline']['mass_units'] if r['baseline'] else None
        assert eq(mapping,a['mapping']) and eq(asdict(pp),a['plan']);v=a['continuation'];assert v['mode']==('sham' if label=='frontier_sham' else 'correct')
        if v['records']:assert v['records'][0]['pre_chemistry']==ch and v['start']==root['clock'] and v['baseline']==root['sha']
        end,x=audit_segment(doc,cc,pp,v['mode'],v,s);tc+=x['committed'];ts+=x['speculative'];o['continuation']=x;future=[r['receipt'] for r in v['records']]
        if label=='unperturbed':l2=append_epoch(q,m,l,g,p,rs+future);values,obs=validate(q,m,l2);spent=l2.spent
        elif label=='baseline_remap':l2=append_epoch(q,m,ll,gg,pp,future) if future else ll;values,obs=validate(q,m,l2);spent=l2.spent
        elif label=='frontier_remap':
            l2=replay_residual(q,m,l.start_tick,l.budget,l.scale,[(g,p,rs)],tt,safe,witness,future) if future else ll;values,obs=validate(q,m,l2);spent=l2.spent
        else:
            values=vv.copy();obs=seen.copy();pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(mapping['facet_zone'],mapping['facet_offset'],strict=True)) for k in range(4)}
            for ar in future:
                for z,j in enumerate(ar['decision']['batches']):
                    if j is None or not ar['qualified'][z]:continue
                    bb=pp.batches[z][j]
                    for po,kb in zip(bb.positions,bb.branches,strict=True):
                        i,k=pos[z,po];assert not obs[i,k];values[i,k]=ar['readback'][z][kb]/pp.scale;obs[i,k]=True
            spent=pair(unpair(ll.spent)+unpair(end.spent))
        assert np.array_equal(values[seen],vv[seen]) and a['old_prefix_exact'] and unpair(spent)<=unpair(l.budget) and eq(spent,a['spent']) and end.next_tick-l.start_tick-1==a['ticks']<=l.max_ticks
        err=float(np.max(abs(values-q.packet.h())));ok=np.array_equal(obs,q.packet.h()>0) and err<=1e-4
        assert a['max_error']==err and a['observed']==int(obs.sum()) and a['required']==int((q.packet.h()>0).sum()) and a['status']==('qualified_support_assisted' if ok and label!='frontier_sham' else 'refused') and a['diagnostic_numeric_match']==ok
        o.update(old_prefix_exact=True,observed=a['observed'],required=a['required'],error=err,ticks=a['ticks'],spent=a['spent'],blocked=block)
    assert len(set(map(digest,prefix_signatures)))==1
    if root_pins:assert len(set(map(digest,root_pins)))==1 and len(root_pins)==3
    assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts,matched_prefix=True,matched_challenge_root=bool(root_pins));return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
