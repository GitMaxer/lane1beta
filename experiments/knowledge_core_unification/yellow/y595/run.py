"""Controlled one-step pre-safe/current-unsafe viability, no prediction authority."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y584.resources import state,install_load_observer,transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y594.predict import predict,choose_challenge,EPS
from experiments.knowledge_core_unification.yellow.y485.online import unpair
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28561,28563,28567);WAIT=128;ARMS=('frozen_stock','predicted_stock','predicted_sham')

def run(seed,assets,directory):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
    f=directory/f'{seed}.json';d=dict(seed=seed,status='running',physical_ticks=0,preview_ticks=0,arms={})
    def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
    try:
        t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
        core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
        assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2 and getattr(core,'external_sleep_phase_fn',None) is None
        x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['extra_prep']=[];wt=learned(core);st=clocks(core)
        for i in range(32):
            o=core.life.tick(core,x,hippocampal_learning_override=False);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==st[0]+i+1;d['extra_prep']+=ff;d['physical_ticks']+=1
        assert learned(core)==wt and clocks(core)==(st[0]+32,st[1]+32)
        trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);cfg=asdict(core.chemistry.physiology_cfg);pre0=state(core);initial=chemistry(core)
        w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
        g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cs,p=build(q,m,g,trees,budget_multiple=1.)
        d.update(initial_chemistry=initial,initial_resource=pre0,rest_clock=clocks(core),rest_rng=rng_pin(),weight=wt,source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,geometry=asdict(g),plan=asdict(p),phys_cfg=cfg,trees=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees]);save()
        d['base_resource']=pre0;d['base_clock']=clocks(core);d['wait_limit']=WAIT;wait_file=directory/f'{seed}.wait.jsonl';waited=0;stop='fixed_wait_no_eligible_actual_prior_load';chall=None
        with wait_file.open('w') as stream:
            for i in range(WAIT+1):
                pre0=state(core);now=chemistry(core)
                if not all(safety(now)):stop='natural_safety_boundary_before_control';break
                chall=choose_challenge(pre0,cfg,g.demand)
                if chall is not None:stop='first_actual_eligible_prior_load';break
                if i==WAIT:break
                ctx,rows=install_load_observer(core)
                with ctx:o=core.life.tick(core,x,hippocampal_learning_override=False)
                post=state(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and len(rows)==1
                rw=transition(pre0,post,rows[0],dict(tick=post['tick'],scope='actual_source_free_wait'),ff[0]);dt=core.chemistry.last_inputs['dt_ms'];err=pools(pre0,post,dt,cfg)
                stream.write(json.dumps(dict(pre=pre0,post=post,resource=rw,frame=ff[0],dt=dt,pool_error=err),separators=(',',':'),allow_nan=False)+'\n');stream.flush();waited+=1;d['physical_ticks']+=1
        assert learned(core)==wt and q.validate(m).payload==before
        d.update(wait_stop=stop,wait_ticks=waited,wait_sha=sha256(wait_file.read_bytes()).hexdigest(),initial_resource=pre0,rest_clock=clocks(core),rest_rng=rng_pin(),challenge=chall);save()
        if chall is None:d['status']='complete';d['admission']=stop;save();return
        z=chall['zone'];core.chemistry.zone_ado[z]=chall['imposed_ado'];pre=state(core);ch=chemistry(core);pr=predict(pre,cfg);assert all(safety(ch)) and pr['definitely_local_blocked'][z] and pr['conservative_safe'][z] is False and learned(core)==wt
        root=state_hash(core);l=begin(q,m,clocks(core)[0],p.budget,p.scale);safe=pr['conservative_safe'];witness=solve_current(q,m,l,trees,safe)
        d.update(admission='controlled_pre_safe_crossing',challenge_chemistry=ch,challenge_resource=pre,prediction=pr,witness=witness,root_sha=root);save()
        with core.evaluation_context():
            owner=state_hash(core);ctx,rows=install_load_observer(core)
            with ctx:o=core.life.tick(core,x,hippocampal_learning_override=False)
            post=state(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and len(rows)==1
            rw=transition(pre,post,rows[0],dict(tick=post['tick'],scope='actual_no_drive_diagnostic'),ff[0]);err=pools(pre,post,core.chemistry.last_inputs['dt_ms'],cfg)
            assert max(abs(a-b) for a,b in zip(pr['predicted_local_ado'],post['ado']))<=4e-15 and max(abs(a-b) for a,b in zip(pr['predicted_local_atp'],post['atp']))<=4e-15
            actual=chemistry(core);assert actual['ado'][z]>.75 and not safety(actual)[z]
            d['diagnostic']=dict(owner=owner,resource=rw,frame=ff[0],dt=core.chemistry.last_inputs['dt_ms'],pool_error=err,actual_chemistry=actual)
        d['physical_ticks']+=1;assert state_hash(core)==root and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==wt;save()
        for label in ARMS:
            if label!='frozen_stock' and witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):
                d['arms'][label]=dict(status=witness['result']['status']);save();continue
            c=dict(committed=0,preview=0)
            def checkpoint(v):
                with (directory/f'{seed}.{label}.journal.jsonl').open('a') as h:h.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
                (directory/f'{seed}.progress.json').write_text(json.dumps(dict(mode=label,counts=c)))
            with core.evaluation_context():
                armroot=dict(sha=state_hash(core),clock=clocks(core),rng=rng_pin(),chemistry=chemistry(core));mode='sham' if label=='predicted_sham' else 'correct'
                if label=='frozen_stock':
                    end,r=advance(core,q,m,cs,p,start(p,l.start_tick),mode,c,checkpoint,64);future=[x['receipt'] for x in r['records']];ll=append_epoch(q,m,l,g,p,future) if future else l;v,seen=validate(q,m,ll);spent=ll.spent
                else:
                    dd=detached_plan(q,m,l,trees,safe,witness);cc,pp=dd['codecs'],dd['plan'];end,r=advance(core,q,m,cc,pp,start(pp,l.start_tick),mode,c,checkpoint,64);future=[x['receipt'] for x in r['records']]
                    if mode=='correct':ll=replay_residual(q,m,l.start_tick,l.budget,l.scale,[],trees,safe,witness,future) if future else l;v,seen=validate(q,m,ll);spent=ll.spent
                    else:
                        h=q.packet.h();v=np.zeros_like(h);seen=np.zeros(h.shape,bool);g1=witness['result']['selected'];pos={(a,j+k):(i,k) for i,(a,j) in enumerate(zip(g1['facet_zone'],g1['facet_offset'],strict=True)) for k in range(4)}
                        for ar in future:
                            for a,j in enumerate(ar['decision']['batches']):
                                if j is None or not ar['qualified'][a]:continue
                                b=pp.batches[a][j]
                                for k,kb in zip(b.positions,b.branches,strict=True):i,jj=pos[a,k];assert not seen[i,jj];seen[i,jj]=True;v[i,jj]=ar['readback'][a][kb]/pp.scale
                        spent=end.spent
                err=float(np.max(abs(v-q.packet.h())));ok=np.array_equal(seen,q.packet.h()>0) and err<=1e-4;assert unpair(spent)<=unpair(l.budget)
                d['arms'][label]=dict(status='qualified_support_assisted' if ok and mode=='correct' else 'refused',root=armroot,continuation=r,observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),error=err,ticks=r['route_ticks'],spent=spent)
            assert state_hash(core)==root and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==wt and q.validate(m).payload==before
            d['physical_ticks']+=c['committed'];d['preview_ticks']+=c['preview'];save();print(seed,label,d['arms'][label]['status'],c,flush=True)
        d['status']='complete';save()
    except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
