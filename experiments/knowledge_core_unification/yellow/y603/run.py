"""Natural physiology observatory, no forced chemistry or route."""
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
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze,PROMPTS
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y589.joint import residual_joint
from experiments.knowledge_core_unification.yellow.y584.resources import state,install_load_observer,transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools,classify,thresholds
from experiments.knowledge_core_unification.yellow.y485.online import unpair,pair
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28601,28603,28607);HORIZON=2048;ARMS=('frozen_stock','frontier_stock','frontier_joint','frontier_sham')

def run(seed,assets,directory):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
    f=directory/f'{seed}.json';journal=directory/f'{seed}.natural.jsonl';d=dict(seed=seed,status='running',physical_ticks=0,preview_ticks=0,horizon=HORIZON,tick_units=768,cumulative_units=6144,arms={})
    def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
    try:
        t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
        core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
        assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2 and getattr(core,'external_sleep_phase_fn',None) is None
        trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);wt=learned(core);cfg=asdict(core.chemistry.physiology_cfg)
        w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
        initial=chemistry(core);g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cs,p=build(q,m,g,trees,budget_multiple=1.)
        d.update(initial_chemistry=initial,initial_clock=clocks(core),initial_weight=wt,source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,geometry=asdict(g),plan=asdict(p),phys_cfg=cfg,thresholds=thresholds(cfg),trees=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees]);save()
        stimuli=[core.compute_stimulus_vec64(core.encode_text(v)) for v in PROMPTS];d['stimulus_pins']=[packed(x)['sha'] for x in stimuli];d['context_block']=8;stop='horizon_no_eligible_crossing';maxerr=0.
        with journal.open('w') as stream:
            for i in range(HORIZON):
                pre=state(core);assert pre['phase']=='awake' and classify(chemistry(core),g.demand)=='continue'
                context,rows=install_load_observer(core)
                k=(i//8)%4;x=stimuli[k]
                with context:o=core.life.tick(core,x,hippocampal_learning_override=False)
                d['physical_ticks']+=1;post=state(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and len(rows)==1 and ff[0]['tick']==post['tick']==pre['tick']+1
                witness=transition(pre,post,rows[0],dict(tick=post['tick'],scope='observational_stock_no_intervention'),ff[0]);dt=core.chemistry.last_inputs['dt_ms'];err=pools(pre,post,dt,cfg);maxerr=max(maxerr,err);ch=chemistry(core);status=classify(ch,g.demand)
                stream.write(json.dumps(dict(pre=pre,post=post,frame=ff[0],resource=witness,dt=dt,pool_error=err,classification=status,context_index=k,actual_stimulus=packed(x)),separators=(',',':'),allow_nan=False)+'\n');stream.flush()
                if (i+1)%64==0 or status!='continue':(directory/f'{seed}.progress.json').write_text(json.dumps(dict(ticks=i+1,status=status,chemistry=ch,max_pool_error=maxerr)))
                if status!='continue':stop=status;break
        assert learned(core)==wt and q.validate(m).payload==before
        d.update(observation_ticks=i+1,observation_stop=stop,observation_sha=sha256(journal.read_bytes()).hexdigest(),max_pool_error=maxerr,rest_clock=clocks(core),rest_rng=rng_pin(),rest_sha=state_hash(core),rest_chemistry=chemistry(core),weight=wt);save()
        d['status']='complete';save();print(seed,stop,d['observation_ticks'],d['physical_ticks'],d['preview_ticks'],flush=True)
    except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
