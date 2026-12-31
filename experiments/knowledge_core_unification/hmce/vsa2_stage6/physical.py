"""Physical Stage6 readout experiment on exact common Wave16.
Separate source-grounded reference cohort, NOT autonomous HKB navigation.
Actual Flat physical ticks, D1-D7 branch voltage/activation, Mesh/spikes.
Learn detached diagnostic readout and bounded alpha modulation from FIT
physical responses; test on held cue families at same fixed native weights.
"""
import argparse,json,random
import numpy as np
import torch
from pathlib import Path
from hashlib import sha256
from ...hkb.body import KnowledgeBody
from ...hkb.lattice import Field
from ...hkb.contract import LABELS,encode
from ...hkb.relation_example import event
from ...hkb.superposition import Memory,_probe
from ...hkb.joint import factual
from ...global_merge.experience_core import ExperienceCore
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from ..vsa2_stage3.native_input import ROOT,ASSETS
from .corpus import FIELDS
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
CUES=("What does charge indicate in this report?","Explain charge in the current record.",
      "Which meaning of charge applies here?","Clarify charge in the observed result.")
STATES=('electric','legal','financial')
PLACE=('hmce6-physical','same-observation',23)
KEY=(*PLACE,'meaning','concept','observed-object','descriptor')
GAIN=.65
TICKS=4
def source_packet(revision,group,field):
    return event('semantic-case',group,KEY[5],KEY[3],'sensor',partition='fit',revision=revision,
                 scope=PLACE[0],context=PLACE[1],time=PLACE[2],
                 after={LABELS[i]:list(p) for i,l,p in field.rows},
                 after_levels={LABELS[i]:l for i,l,p in field.rows})
def reference_memory(seed):
    body=KnowledgeBody('hmce6-physical',['observed-object','sensor'],{'meaning':('concept','descriptor')})
    owner=ExperienceCore(body,'hmce6-physical-owner',scope=PLACE[0])
    records=[];history=[];pins=[]
    for j,s in enumerate(STATES):
        expected=Field(tuple(sorted(FIELDS[s])))
        changes=owner.revise(tuple(source_packet(j,g,expected) for g in ('red','blue')),expected_digest=owner.digest())
        pins=[c.receipt for c in changes]
        _,b=owner.views();m=Memory.acquire(b,('meaning',),width=256,seed=seed);n=Memory.acquire(b,('meaning',),width=512,seed=seed)
        status,f=m.recover(KEY);s2,f2=n.recover(KEY)
        assert status==s2=='recovered' and factual(b,_probe(KEY)).paired.rows==expected.rows
        np.testing.assert_allclose([p for i,l,p in f.rows],[p for i,l,p in expected.rows],rtol=0.,atol=1e-8)
        np.testing.assert_allclose([p for i,l,p in f2.rows],[p for i,l,p in expected.rows],rtol=0.,atol=1e-8)
        records.append((f,expected));history.append(dict(revision=j,owner=owner.digest(),width256=m.generation,width512=n.generation,field=f.rows,source_pins=pins))
    owner.revise(revocations=(pins[0],),expected_digest=owner.digest())
    _,b=owner.views();denied=Memory.acquire(b,('meaning',),width=256,seed=seed).recover(KEY)[0]
    assert denied=='missing'
    return records,history,owner.digest()
def learn(a,b):
    # All rows are physical fit responses; group=cue, balanced labels.
    x=np.asarray(a,float);y=np.eye(3)[np.asarray(b,int)]
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-5);z=(x-mean)/scale;z=np.c_[z,np.ones(len(z))]
    weights=z.T@np.linalg.solve(z@z.T+.5*np.eye(len(z)),y)
    return mean,scale,weights
def score(model,x,y):
    mean,scale,w=model;x=(np.asarray(x,float)-mean)/scale;z=np.c_[x,np.ones(len(x))]@w
    preds=[];margins=[]
    for v in z:
        o=np.argsort(v);m=float(v[o[-1]]-v[o[-2]]);margins.append(m);preds.append(int(o[-1]) if m>1e-8 else None)
    a=sum(p is not None for p in preds);c=sum(p==int(t) for p,t in zip(preds,y))
    return dict(n=len(y),correct=c,wrong=a-c,refused=len(y)-a,predictions=preds,margins=margins)
def feature(row,key):
    if key=='all7':return row['branches'].ravel()
    if key.startswith('D'):return row['branches'][:,int(key[1:])-1].ravel()
    return row[key].ravel()
def pack(row):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in row.items()}
def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    records,history,revoked=reference_memory(seed)
    core=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        # All native plasticity and dialogue writes disabled. Only the bounded
        # detached alpha intervention below is made on disposable runtime.
        core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
        core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        z=np.stack([code(f) for f,e in records]);flat=np.stack([code(e) for f,e in records])
        np.testing.assert_allclose(z,flat,atol=1e-8,rtol=0.)
        queries=np.stack([core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float) for t in CUES])
        rotation,rank,dim=compile_sham(queries,seed+73411)
        panel=np.stack([interact(x,v,GAIN) for x in queries for v in z])
        sham=np.stack([interact(x,rotation@v,GAIN) for x in queries for v in z])
        direct=np.stack([interact(x,v,GAIN) for x in queries for v in flat])
        gram=float(np.max(abs(panel@panel.T-sham@sham.T)))
        fpgram=float(np.max(abs(panel.astype('<f4').astype(float)@panel.astype('<f4').astype(float).T-sham.astype('<f4').astype(float)@sham.astype('<f4').astype(float).T)))
        assert gram<1e-9 and fpgram<1e-6
        base=core.export_runtime_state()
        def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        pin=digest();rtorch=torch.random.get_rng_state();rnp=np.random.get_state();rr=random.getstate()
        start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        assert all(col.dendrite.k==7 for col in core.moe_cortex.columns)
        ticks=0
        def restore():
            core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(rtorch);np.random.set_state(rnp);random.setstate(rr)
            if digest()!=pin:raise RuntimeError('native rollback not exact')
        def arr(x):return x.detach().float().cpu().contiguous().numpy().copy()
        def trial(x,arm,cue,state,gate=None,ablate=None):
            nonlocal ticks
            restore()
            if gate is not None or ablate is not None:
                for col in core.moe_cortex.columns:
                    a=col.dendrite.alpha
                    scale=torch.as_tensor(gate if gate is not None else np.where(np.arange(7)==ablate,0.,1.),dtype=a.dtype,device=a.device)
                    changed=a*scale
                    # Keep total somatic branch gain per neuron matched.
                    changed*=a.sum(-1,keepdim=True)/changed.sum(-1,keepdim=True)
                    assert torch.allclose(changed.sum(-1),a.sum(-1),atol=2e-6,rtol=1e-6)
                    col.dendrite.alpha=changed
            row={k:[] for k in ('branches','router','gate','spikes','mesh','l5','chemistry')}
            a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            for _ in range(TICKS):
                out=core._single_tick_cortical_step(a,hippocampal_learning_override=False);frame=out.zone_event_frames[-1]
                channel=[]
                for col in core.moe_cortex.columns:
                    d=col.dendrite
                    channel.extend([arr(d.branch_v).reshape(-1,7).mean(0),arr(d._last_branch_act).reshape(-1,7).mean(0)])
                row['branches'].append(np.stack(channel))
                for k,v in (('router',frame.router_input),('gate',out.gating_weights),('spikes',out.zone_spikes),('mesh',out.mesh_activity),('l5',out.combined_l5_drive)):
                    row[k].append(arr(v).reshape(-1))
                s=core.chemistry.s
                row['chemistry'].append([float(getattr(s,k)) for k in ('ach','ne','da','ht5','atp','ado') if hasattr(s,k) and np.isscalar(getattr(s,k))])
            assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+TICKS,start[1]+TICKS)
            ticks+=TICKS
            q={k:np.stack(v) for k,v in row.items()}
            # [tick, 7, column*2] for individual true channel readout diagnostics.
            q['branches']=q['branches'].transpose(0,2,1)
            assert all(np.isfinite(v).all() for v in q.values())
            fp.write(json.dumps(dict(seed=seed,track='physical',arm=arm,cue=cue,state=state,
                     input_sha=sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest(),
                     alpha_gate=None if gate is None else list(map(float,gate)),ablate=ablate,raw=pack(q)),allow_nan=False)+'\n')
            return q
        rows={}
        for arm,stim in (('stock',np.repeat(queries,3,axis=0)),('bound',panel),('gram_sham',sham)):
            rows[arm]=[trial(x,arm,i//3,i%3) for i,x in enumerate(stim)]
            if arm=='stock':
                assert all(all(np.array_equal(rows[arm][i][k],rows[arm][i//3*3][k]) for k in rows[arm][i]) for i in range(len(stim)))
        labels=np.tile(np.arange(3),len(CUES));train=6;metrics={};models={}
        keys=tuple(f'D{k}' for k in range(1,8))+('all7','mesh','l5','spikes','router','gate')
        for arm,rs in rows.items():
            results={}
            for key in keys:
                v=np.stack([feature(q,key) for q in rs]);m=learn(v[:train],labels[:train])
                results[key]=score(m,v[train:],labels[train:])
                if arm=='bound':models[key]=m
            metrics[arm]=results
        # Learn channel selectivity from fit responses only. Causal alpha
        # scaling tested on held inputs with same incoming Gram and weights.
        gains=[]
        for k in range(1,8):
            v=np.stack([feature(q,f'D{k}') for q in rows['bound'][:train]])
            means=np.stack([v[labels[:train]==s].mean(0) for s in range(3)])
            within=np.mean((v-means[labels[:train]])**2)
            between=np.mean((means-means.mean(0))**2)
            gains.append(float(between/(within+1e-8)))
        g=np.log1p(gains);g=(g-g.mean())/max(np.max(abs(g-g.mean())),1e-12);g=1.+.2*g
        perm=np.random.default_rng(seed+9007).permutation(7)
        gsh=g[perm]
        gates={}
        for arm,weights in (('learned_alpha',g),('permuted_alpha',gsh)):
            rs=[trial(panel[i],arm,i//3,i%3,weights) for i in range(train,len(panel))]
            gates[arm]=dict(gains=weights.tolist(),metrics={key:score(models[key],np.stack([feature(q,key) for q in rs]),labels[train:]) for key in keys},
                            physical_mesh_delta=[float(np.linalg.norm(q['mesh']-baseq['mesh'])) for q,baseq in zip(rs,rows['bound'][train:])])
        # Every D1-D7 contribution individually intervened on fixed held cue.
        ablation=[]
        for j in range(7):
            q=trial(panel[train],'branch_ablation',train//3,0,ablate=j);b=rows['bound'][train]
            ablation.append(dict(channel=j+1,branch_delta=float(np.linalg.norm(q['branches']-b['branches'])),
                mesh_delta=float(np.linalg.norm(q['mesh']-b['mesh'])),l5_delta=float(np.linalg.norm(q['l5']-b['l5'])),
                spike_delta=float(np.linalg.norm(q['spikes']-b['spikes']))))
        # Equal-information direct readout and source revocation -> exact bypass.
        flatq=trial(direct[train],'flat_control',train//3,0)
        flat_exact=all(np.array_equal(flatq[k],rows['bound'][train][k]) for k in flatq)
        bypass=trial(queries[0],'revoked_stock',0,2)
        assert all(np.array_equal(bypass[k],rows['stock'][0][k]) for k in bypass)
        restore()
        result=dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_history=history,revoked_generation=revoked,
                    field_width_parity=True,flat_code_max_delta=float(np.max(abs(z-flat))),flat_fp32_input_equal=bool(np.array_equal(panel.astype('<f4'),direct.astype('<f4'))),
                    flat_physical_exact=flat_exact,gram_delta=gram,native_gram_delta=fpgram,sham_rank=rank,sham_complement=dim,
                    gain=GAIN,physical_ticks=ticks,fit_cues=2,held_cues=2,learned_native_weights=False,learned_detached_readout=True,
                    physical_alpha_intervention=True,metrics=metrics,fit_selectivity=gains,gates=gates,ablation=ablation,
                    exact_revoked_stock=True,exact_rollback=True,initial_runtime_pin=pin,clock_after_restore=start)
        print(seed,'ticks',ticks,'mesh', {a:r['mesh'] for a,r in metrics.items()},'D7/all', {a:r['all7'] for a,r in metrics.items()},'alpha',{a:r['metrics']['mesh'] for a,r in gates.items()},flush=True)
        return result
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args()
    res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
