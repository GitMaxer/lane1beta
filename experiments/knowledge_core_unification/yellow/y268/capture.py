"""Exact native Mesh transfer observations under explicit scheduled HKB gain."""
from __future__ import annotations
import argparse,base64,json,random
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,world
from experiments.knowledge_core_unification.hkb.superposition import Memory as HMemory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import code,interact
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,Pair,learn_theta
from ziwago.organism.trainer_handoff import data_sha256
from ..y266.gain import GainPlan

SEEDS=(21611,21613,21617)
CUES=(("Describe this sensor observation.","Read the current sample."),
      ("What does the instrument indicate?","Summarize the measurement."),
      ("Interpret the recorded condition.","State the verified reading."),
      ("Report the observed status.","What was registered by the sensor?"),
      ("Give the documented value.","Describe the current evidence."))
SPLITS=('basis','fit','val','gaincal','held')
COUNTS=(8,16,16,16,8)
ANCHORS=(.35,.55,.75)
MID=(.4,.5,.6,.7)
HELD=((.4,.7),(.6,.5),(.5,.4),(.7,.6))
def pack(x):
    x=np.ascontiguousarray(x,dtype='<f4');raw=x.tobytes()
    return dict(shape=list(x.shape),sha256=sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
def unpack(o):
    raw=base64.b64decode(o['base64'],validate=True)
    assert sha256(raw).hexdigest()==o['sha256']
    return np.frombuffer(raw,dtype='<f4').reshape(o['shape']).astype(float)
def windows(v,width):
    if width==256:return [v[i] for i in range(3,len(v),4)]
    if width==512:return [np.r_[v[i-2],v[i]] for i in range(3,len(v),4)]
    raise ValueError('native working width')

def capture(core,seed,torch):
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    loop=core.spiking_language_loop
    W=loop.mesh_vector_encoder.detach().float().cpu().contiguous().clone()
    assert W.shape==(128,256)
    enc=pack(W.numpy());w=world(seed+20000,64);body=w.body
    a=HMemory.acquire(body,('sense',),width=256,seed=seed);b=HMemory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist()
    base=core.export_runtime_state();pin=digest()
    rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0;rows=[];checked=False
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        if digest()!=pin:raise RuntimeError('rollback mismatch')
    off=0
    for part,count,texts in zip(SPLITS,COUNTS,CUES,strict=True):
        for i,who in enumerate(names[off:off+count]):
            key=(*HOME,'sense','agent',who,'patient');fa=factual(body,_probe(key));aa=a.recover(key);bb=b.recover(key)
            assert aa[0]==bb[0]=='recovered' and a.current() and b.current()
            np.testing.assert_allclose(values(aa[1]),values(bb[1]),atol=1e-8,rtol=0.)
            np.testing.assert_allclose(values(aa[1]),values(fa.paired),atol=1e-8,rtol=0.)
            z=code(aa[1]);text=texts[i%2];ids=core.encode_text(text)
            cue=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
            schedules=(((.2,.75),) if part=='basis' else tuple((.2,g) for g in ANCHORS) if part in ('fit','val') else ((.2,MID[i%4]),) if part=='gaincal' else ((.2,*HELD[i%4]),))
            ref=None
            for schedule in schedules:
                restore();raw=[];project=[];winners=[];frames=[]
                for g in schedule:
                    x=torch.as_tensor(interact(cue,z,g),dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
                    for _ in range(4):
                        out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1];frames.append(f)
                        q=f.mesh_activity.detach().float().cpu().mean(dim=0).reshape(-1).contiguous()
                        hit=int(torch.count_nonzero(f.mesh_final_source>=0).item());v=q if hit else torch.zeros_like(q)
                        raw.append(q.numpy().copy());project.append((v@W).numpy().copy());winners.append(hit)
                dt=4*len(schedule);ticks+=dt
                end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));assert end==(start[0]+dt,start[1]+dt)
                raw=np.stack(raw);project=np.stack(project)
                if ref is None:ref=project[:4].copy()
                else:assert np.array_equal(ref,project[:4])
                if not checked:
                    SpikingLanguageLoop.cortical_features(loop,SimpleNamespace(zone_event_frames=tuple(frames)))
                    bins=torch.nn.functional.adaptive_avg_pool1d(torch.as_tensor(project).T.unsqueeze(0),loop.temporal_bins).squeeze(0).T
                    np.testing.assert_allclose(loop.last_mesh_vector_bins.detach().cpu().numpy(),bins.numpy(),atol=2e-6,rtol=1e-6)
                    checked=True
                assert torch.equal(loop.mesh_vector_encoder.detach().float().cpu(),W)
                rows.append(dict(split=part,source=who,cue=text,ids=list(map(int,ids)),pins=list(fa.evidence.pins),
                                 gains=list(schedule),winners=winners,raw=pack(raw),vectors=pack(project)))
            print(seed,part,i,flush=True)
        off+=count
    restore()
    return dict(seed=seed,physical_ticks=ticks,owner_pin=pin,clock=start,encoder=enc,native_projection_verified=checked,
                memory256=a.generation,memory512=b.generation,rollback_exact=True,rows=rows,no_native_training=True)

def evaluate(capture,width):
    rows=capture['rows'];basis=[];by={p:[] for p in SPLITS}
    def pair(r,context,role,tag):
        v=windows(unpack(r['vectors']),width)
        return Pair(context,role,tag+':group:'+r['source'],tag+':source:'+r['source'],0,v[0],v[1])
    for r in rows:by[r['split']].append(r)
    for r in by['basis']:basis.append(pair(r,'basis','basis','basis'))
    summary=dict(width=width,fit_role_counts={},val_counts={},certificate={},zero_source=0,
        basis_cues=len({p.cue_pin for p in basis}),basis_sources=len(basis),
        basis_residual_rank=int(np.linalg.matrix_rank(np.stack([p.y-p.x for p in basis]))))
    try:theta=learn_theta(width,4,tuple(basis))
    except ValueError as ex:summary.update(status='basis_refused',reason=str(ex));return summary
    m=Memory(theta);knots=tuple((g,k) for g,k in zip((0.,.5,1.),('g0','g1','g2'),strict=True))
    for (t,k),native_g in zip(knots,ANCHORS,strict=True):
        f=[pair(r,'ctx',k,'fit:'+k) for r in by['fit'] if abs(r['gains'][1]-native_g)<1e-9]
        v=[pair(r,'ctx',k,'val:'+k) for r in by['val'] if abs(r['gains'][1]-native_g)<1e-9]
        accepted=0
        for row in f:
            if np.linalg.norm(row.x)<=1e-12:summary['zero_source']+=1;continue
            accepted+=m.acquire(row) is not None
        cert=m.certify('ctx',k,tuple(v));summary['fit_role_counts'][k]=dict(n=len(f),accepted=accepted);summary['val_counts'][k]=len(v)
        summary['certificate'][k]=None if cert is None else dict(passed=bool(cert.passed),fit=float(cert.fit_relative) if np.isfinite(cert.fit_relative) else None,validation=float(cert.validation_relative) if np.isfinite(cert.validation_relative) else None,worst=float(cert.worst_relative) if np.isfinite(cert.worst_relative) else None)
    if any(v is None or not v['passed'] for v in summary['certificate'].values()):
        summary['status']='anchor_refused';return summary
    cal=[]
    for r in by['gaincal']:
        g=(r['gains'][1]-.35)/.4;cal.append((g,pair(r,'ctx','cal','cal')))
    try:plan=GainPlan.compile(m,'ctx',knots,tuple(cal))
    except ValueError as ex:summary.update(status='gain_validation_refused',reason=str(ex));return summary
    if plan is None or not plan.qualified:
        summary.update(status='gain_validation_refused',metrics=None if plan is None else plan.metrics);return summary
    held=[]
    for r in by['held']:
        x,y,z=windows(unpack(r['vectors']),width);g1,g2=[(g-.35)/.4 for g in r['gains'][1:]]
        s,a=plan.read(x,g1);s2,b=plan.read(a,g2) if a is not None else ('refused_first',None)
        k1=min(knots,key=lambda k:abs(k[0]-g1))[1];k2=min(knots,key=lambda k:abs(k[0]-g2))[1]
        n1=m.read(x,'ctx',k1).vector;n2=m.read(n1,'ctx',k2).vector if n1 is not None else None
        held.append(dict(source=r['source'],first=s,second=s2,first_error=None if a is None else float(np.linalg.norm(a-y)),
                         nearest_first=None if n1 is None else float(np.linalg.norm(n1-y)),nearest_second=None if n2 is None else float(np.linalg.norm(n2-z)),
                         second_error=None if b is None else float(np.linalg.norm(b-z)),
                         identity_first=float(np.linalg.norm(x-y)),identity_second=float(np.linalg.norm(x-z))))
    summary.update(status='qualified_candidate',metrics=plan.metrics,held=held);return summary

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);seed=a.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:c=capture(core,seed,torch)
    finally:core.close()
    out=dict(scope='actual native Mesh controlled external gain trajectories; no native training',assets=ASSETS,torch=torch.__version__,capture=c,evaluation=[])
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    out['evaluation']=[evaluate(c,w) for w in (256,512)]
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
