"""Native prospective combined residual frontier and joint tonic challenge."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y589.joint import residual_joint
from experiments.knowledge_core_unification.yellow.y448.run import frame
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,remaining,validate
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import unpair,pair
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,verify_current
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28521,28523,28527)
ARMS=('unperturbed','baseline_remap','frontier_remap','frontier_joint','frontier_joint_sham')

def run(seed,assets,directory):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
    f=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='one-nominal-dose budget, sustained preparation, actual residual frontier plus joint tonic',tick_units=768,cumulative_units=6144,physical_ticks=0,preview_ticks=0,arms={})
    def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
    try:
        assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
        t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
        core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
        d['extra_prep']=[];d['prep_before_weight']=learned(core);st=clocks(core);xx=core.compute_stimulus_vec64(core.encode_text(PROMPT))
        for i in range(32):
            a=core.life.tick(core,xx,hippocampal_learning_override=False);ff=[frame(f) for f in a.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==st[0]+i+1;d['extra_prep']+=ff;d['physical_ticks']+=1
        assert clocks(core)==(st[0]+32,st[1]+32);d['prep_after_weight']=learned(core);assert d['prep_before_weight']==d['prep_after_weight']
        trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
        d.update(capacities=caps,weight=learned(core),rest_sha=state_hash(core),rest_clock=clocks(core),rest_rng=rng_pin(),trees=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees])
        w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
        g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs,p=build(q,m,g,trees,budget_multiple=1.);assert p.nominal==p.budget
        d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),geometry=asdict(g),plan=asdict(p));save()
        def arm(label,counter):
            assert verify_current(q,m,g,trees,cs,p,budget_multiple=1.);s=start(p,clocks(core)[0]);l=begin(q,m,clocks(core)[0],p.budget,p.scale);prefix=[];steps=[]
            def checkpoint(raw):
                with (directory/f'{seed}.{label}.journal.jsonl').open('a') as h:h.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
                (directory/f'{seed}.progress.json').write_text(json.dumps(dict(mode=label,counts=counter)))
            for i in range(4):
                if s.status!='running':break
                s,r=advance(core,q,m,cs,p,s,'correct',counter,checkpoint,1);steps.append(r);prefix.extend(x['receipt'] for x in r['records'])
                if not r['records']:break
                ll=append_epoch(q,m,l,g,p,prefix);_,seen=validate(q,m,ll)
                if seen.any():break
            prior=dict(steps=steps,end_clock=clocks(core),end_rng=rng_pin(),end_sha=state_hash(core))
            if not prefix:return dict(status='prefix_no_ticks',prefix=prior)
            ll=append_epoch(q,m,l,g,p,prefix);vv,seen=validate(q,m,ll);prior.update(ledger=asdict(ll),observed=int(seen.sum()))
            pending=(q.packet.h()>0)&~seen
            if not seen.any() or not pending.any() or s.status!='running':return dict(status='prefix_admission_refused',prefix=prior)
            block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));old=chemistry(core);assert all(safety(old))
            if label!='unperturbed':
                with torch.no_grad():core.chemistry.zone_atp[block]=.20;core.chemistry.zone_ado[block]=.80
            ch=chemistry(core);safe=safety(ch);assert safe==((True,)*4 if label=='unperturbed' else tuple(i!=block for i in range(4))) and learned(core)==d['weight']
            root=dict(sha=state_hash(core),rng=rng_pin(),clock=clocks(core),chemistry=ch,blocked=block)
            limit=l.start_tick+l.max_ticks-ll.next_tick+1;witness=None;mapping=None;prefix_epochs=[(g,p,prefix)]
            if label=='unperturbed':cc,pp,ss=cs,p,s;mapping=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset)
            elif label=='baseline_remap':
                rr=remaining(q,m,ll,caps,safe)
                if rr['status']!='mapped_residual':return dict(status=rr['status'],prefix=prior,root=root)
                gg=rr['geometry'];mapping=dict(facet_zone=gg.facet_zone,facet_offset=gg.facet_offset)
                try:cc,pp=build_residual(q,m,ll,gg,trees)
                except ValueError as ex:return dict(status='remaining_dose_refusal',reason=str(ex),prefix=prior,root=root)
                ss=start(pp,ll.next_tick-1)
            else:
                witness=solve_current(q,m,ll,trees,safe)
                if witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):return dict(status=witness['result']['status'],prefix=prior,root=root,witness=witness)
                dd=detached_plan(q,m,ll,trees,safe,witness);cc,pp=dd['codecs'],dd['plan'];c=witness['result']['selected'];mapping=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);ss=start(pp,ll.next_tick-1)
            if label in ('frontier_joint','frontier_joint_sham'):
                jc=dict(shadow=0,stock_probe=0,active_preview=0,committed=0)
                r=residual_joint(core,q,m,l.start_tick,l.budget,l.scale,prefix_epochs,safe,witness,'sham' if label=='frontier_joint_sham' else 'correct',jc,checkpoint,768,6144)
                counter['committed']+=r['route_ticks'];counter['preview']+=r['preview_ticks'];assert jc==r['counts'] and clocks(core)==tuple(root['clock'])
            else:
                ss,r=advance(core,q,m,cc,pp,ss,'correct',counter,checkpoint,limit)
            future=[x['receipt'] for x in r['records']]
            if label=='unperturbed':
                l2=append_epoch(q,m,l,g,p,prefix+future);v,obs=validate(q,m,l2);spent=l2.spent
            elif label=='baseline_remap':
                l2=append_epoch(q,m,ll,gg,pp,future) if future else ll;v,obs=validate(q,m,l2);spent=l2.spent
            elif label in ('frontier_remap','frontier_joint'):
                l2=replay_residual(q,m,l.start_tick,l.budget,l.scale,prefix_epochs,trees,safe,witness,future) if future else ll;v,obs=validate(q,m,l2);spent=l2.spent
            else:
                v=vv.copy();obs=seen.copy();pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(mapping['facet_zone'],mapping['facet_offset'],strict=True)) for k in range(4)}
                for ar in future:
                    for z,j in enumerate(ar['decision']['batches']):
                        if j is None or not ar['qualified'][z]:continue
                        b=pp.batches[z][j]
                        for k,kb in zip(b.positions,b.branches,strict=True):
                            i,jj=pos[z,k];assert not obs[i,jj];v[i,jj]=ar['readback'][z][kb]/pp.scale;obs[i,jj]=True
                spent=pair(unpair(ll.spent)+unpair(r['spent']))
            elapsed=ll.next_tick-l.start_tick-1+r['route_ticks'];assert np.array_equal(v[seen],vv[seen]) and unpair(spent)<=unpair(l.budget) and elapsed<=l.max_ticks and q.validate(m).payload==before
            if label not in ('frontier_joint','frontier_joint_sham'):assert elapsed==clocks(core)[0]-l.start_tick
            error=float(np.max(abs(v-q.packet.h())));ok=np.array_equal(obs,q.packet.h()>0) and error<=1e-4
            return dict(status='qualified_support_assisted' if ok and label!='frontier_joint_sham' else 'refused',diagnostic_numeric_match=bool(ok),prefix=prior,root=root,mapping=mapping,plan=asdict(pp),witness=witness,continuation=r,observed=int(obs.sum()),required=int((q.packet.h()>0).sum()),max_error=error,spent=spent,ticks=elapsed,tonic_units=r.get('tonic_spent_units',0),old_prefix_exact=True)
        for label in ARMS:
            counter=dict(committed=0,preview=0)
            with core.evaluation_context():r=arm(label,counter)
            assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==d['weight'] and q.validate(m).payload==before
            d['physical_ticks']+=counter['committed'];d['preview_ticks']+=counter['preview'];d['arms'][label]=r;save();print(seed,label,r['status'],counter,flush=True)
        d['status']='complete';save()
    except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
