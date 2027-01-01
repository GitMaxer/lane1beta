"""Independent full-vocab HMT-4 sweep at a frozen disposable Blue owner.

Source plane is a controlled difference of actual BPE harmonic coordinates,
NOT an executed HMT-2 role law. Cue was physically presented during free
decoding, replayed at the frozen pre-query owner, not its intermediate state.
No target is passed to the physical sweep, no learning/production activation.
"""
from functools import wraps
from hashlib import sha256
from pathlib import Path
import json,lzma
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,GenerationCase,run_native_generation_probe,scoped as source_scope
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from ziwago.core import threshold_harmonic_plasticity as t
from ziwago.core.harmonic_microzones import compile_native_tokens
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt

def audit(core,code,train,seed,out,*,n_cases=4):
    req(n_cases==4,'fixed source-only panel size')
    frozen=data_sha256(core.export_runtime_state());result=dict(origin='native',seed=seed,full_owner=frozen,scope='controlled_actual_BPE_plane_not_executed_role_law',rows=[],native_ticks=0,status='running')
    out=Path(out)
    def save():
        tpath=out.with_suffix('.tmp');tpath.write_text(json.dumps(result,indent=2,allow_nan=False));tpath.replace(out)
    save()
    g=a.HarmonicGeometry.fixed();receiver=n.capture_receiver(core,g,owner_id='blue23-'+str(seed),module_to_zone=(0,1)*4)
    for i,r in enumerate(sorted(train,key=lambda r:r['key'])[:4]):
        capture=[];F=type(core);orig=F._language_token_distribution
        @wraps(orig)
        def captured(self,*args,**kwargs):
            z=orig(self,*args,**kwargs)
            if self is core:capture.append(z[2].presented_input.detach().clone())
            return z
        F._language_token_distribution=captured
        try:
            with source_scope(core,code,'bound',None,[]):
                post=run_native_generation_probe(core,[GenerationCase(r['key'],'hmt4_predeclared_source',r['prompt'],(r['answer'],))],max_tokens=3,max_physical_ticks=1500,max_seconds=300.,release_adaptation=False)
        finally:F._language_token_distribution=orig
        req(data_sha256(core.export_runtime_state())==frozen,'same native owner after free cue')
        result['native_ticks']+=post['physical_ticks'];save()
        req(bool(capture),'actual post-temporal cue')
        cue=capture[0].reshape(64).float()
        with core.evaluation_context():
            ids=core.encode_text(r['prompt']);src_ids=(ids[0],ids[len(ids)//2]);table=compile_native_tokens(core.vsa_encoder,src_ids,dtype=np.float64)
            target=core.encode_text(r['answer'])[0]
        req(data_sha256(core.export_runtime_state())==frozen,'exact source/target scorer preparation rollback')
        coordinates=g.encode(table.bins);m,p=i%8,i%4;pair=coordinates[1,m,2*p:2*p+2]-coordinates[0,m,2*p:2*p+2]
        d=receiver.maps[m,p]@pair;norm=np.linalg.norm(d)
        if norm<=1e-12:
            result['rows'].append(dict(key=r['key'],status='zero_plane_refused',tick_count=0));save();continue
        # Predeclared .08 cap on full plane; ladder/chemistry selects levels.
        scale=min(1.,.08*float(cue.norm())/norm);pair=pair*scale;d=d*scale
        action=h.PlaneAction(receiver.identity,receiver.owner,'blue23-cal-'+r['key'],int(core.chemistry.tick),m,p,receiver.zones[m],pair,d,1.)
        sweep=nt.collect_sweep(core,receiver,action,cue,disposable=True,max_work_ticks=512,language_onset=True)
        req(data_sha256(core.export_runtime_state())==frozen,'all amplitude arms exact full owner rollback')
        ev=t.assess_sweep(receiver,sweep,target=target)
        ticks=sum(len(arm.frames)for s in sweep.samples for arm in (s.probe.base,s.probe.sham,s.probe.plus,s.probe.minus))
        result['native_ticks']+=ticks
        # Raw public synthetic source experiment receipts are retained locally;
        # compact published record includes full score/physical digests.
        payload=t.export_sweep_receipt(receiver,sweep)
        restored,restored_policy=t.restore_sweep_receipt(receiver,payload,origin='native')
        req(restored.anchor_sha==sweep.anchor_sha and t.assess_sweep(receiver,restored,target=target,policy=restored_policy)==ev,'exact raw receipt roundtrip')
        raw_path=out.with_name(out.stem+'_'+str(i)+'_raw.json.xz')
        raw=lzma.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),preset=3);raw_path.write_bytes(raw)
        summary=[]
        for s,e in zip(sweep.samples,ev.levels):
            arms=(s.probe.base,s.probe.sham,s.probe.plus,s.probe.minus)
            summary.append(dict(fraction=s.fraction,status=e.status,gain=e.gain,margins=e.margins,onset_kind=e.onset_kind,support=e.local_support,score_sha=[sha256(z.scores.tobytes()).hexdigest()for z in arms],argmax=[int(z.vocabulary[np.argmax(z.scores)]) for z in arms],frame_sha=[[f.identity for f in z.frames]for z in arms]))
        result['rows'].append(dict(key=r['key'],source_ids=src_ids,m=m,p=p,plane_norm=float(np.linalg.norm(d)),cue_norm=float(cue.norm()),source_sha=sha256(table.bins.tobytes()).hexdigest(),status=ev.status,levels=summary,bracket=ev.bracket,tick_count=ticks,vocab=len(ev.vocabulary),full_owner_equal=True,raw_xz_sha=sha256(raw).hexdigest(),raw_xz_bytes=len(raw),raw_roundtrip=True,free_correct=post['completed_correct']))
        save();print('HMT4',r['key'],ev.status,ticks,len(ev.vocabulary),flush=True)
    result['status']='complete';save();return result
