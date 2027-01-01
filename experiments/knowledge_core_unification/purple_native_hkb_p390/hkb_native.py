"""Frozen native HKB relation -> source affordance cue, exposed diagnostic.
Actual HKB M source/field lifecycle; no answer token, logits, local PA or
learned parameter writes in the bridge. Native outputs are scored separately.
"""
import argparse
import functools
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import random
import numpy as np
from .exposed_requal import CHECKPOINT_SHA,OLD_PIN,SOURCE,sha
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache

CONSUMERS='5b09b0fff5891fb31050df9559ff7d9808c37070821295ecfb8fd6611da9bba9'
SEED=12047;GAIN=.5
ARMS=('stock','hd256','hd512','flat','frozen','sham')
FORMS=('The lamp identified as {} in {} light has a recorded color. Name it.','What color was assigned to the {} lamp under {} light?')


def tsha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def manifest_verify(root):
    m=json.loads((root/'HKB_CONSUMERS.json').read_text());files=m['files'];assert m['source_count']==len(files) and hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()==CONSUMERS
    for p,h in files.items():assert sha(root/p)==h


def cue(base,prototype,sham,torch):
    """Fixed 0.5 blend, norm-preserving equal-angle orthogonal cue sham."""
    norm=base.norm();assert float(norm)>0.
    v=base/norm;p=prototype.to(v);p=p/p.norm();q=(1-GAIN)*v+GAIN*p;u=q/q.norm();c=torch.clamp(torch.dot(v,u),-1.,1.);res=u-c*v
    if sham:
        v0=torch.roll(res,17,dims=-1);v0=v0-torch.dot(v0,v)*v
        if float(res.norm())>1e-8:
            unit=res/res.norm();v0=v0-torch.dot(v0,unit)*unit
        if float(v0.norm())<1e-6:raise ValueError('degenerate sham orientation')
        u=c*v+res.norm()*(v0/v0.norm())
    out=u*norm;return out,dict(input_norm=float(norm),output_norm=float(out.norm()),angle_cos=float(torch.dot(v,u)),chord=float((out-base).norm()),base_sha=tsha(base),cue_sha=tsha(out))


def run(core,torch):
    cls=type(core);owner=core.spiking_language_loop;lcls=type(owner);ctx0=cls.evaluation_context;pole0=cls.compute_clause_attractor_poles;present0=cls._present_language_window;pred0=lcls.predict
    cache=ExternalEvaluationBackupCache();trace=[];scores=[];applications=[];active=None
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def rngpin():
        n=np.random.get_state();return (hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),tsha(torch.random.get_rng_state()),hashlib.sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
    def matrices():
        out={'projector':owner.w_projector,'sdr_projection':core.vsa_encoder.w_proj,'router':core.moe_cortex.w_router,'mesh_zone':core.moe_cortex.synaptic_mesh.zone_connection_weights,'mesh_rec':core.moe_cortex.synaptic_mesh.recurrent_connection_weights}
        for i,col in enumerate(core.moe_cortex.columns):
            for name in ('w_ff','w_fb','w_rec'):
                syn=getattr(col,name)
                for key in ('w_slow','w_fast'):out[f'{i}:{name}:{key}']=getattr(syn,key)
            for key in ('w_syn','w_apical_gate'):
                if hasattr(col.dendrite,key):out[f'{i}:dendrite:{key}']=getattr(col.dendrite,key)
        return data_sha256(out)
    @functools.wraps(ctx0)
    def ctx(self,*args,**kw):
        if self is core:kw['external_backup_cache']=cache;kw['strict_content']=True
        return ctx0(self,*args,**kw)
    @functools.wraps(pole0)
    def poles(self,prompt,*args,**kw):
        rows=pole0(self,prompt,*args,**kw)
        if self is not core or active is None or prompt!=active['prompt'] or active['value'] is None:return rows
        if len(rows)!=1:applications.append(dict(status='multiple_poles',count=len(rows)));return rows
        base=rows[0];proto=prototypes[active['value']];out,statistics=cue(base,proto,active['arm']=='sham',torch)
        applications.append({'status':'applied','value':active['value'],'source_proof':active['receipt'].get('proof'),'source_request_sha':active['receipt']['request_sha'],'native_input':statistics})
        return [out]
    @functools.wraps(present0)
    def present(self,x,*args,**kw):
        out=present0(self,x,*args,**kw)
        if self is core:
            frames=tuple(out.zone_event_frames); masks=[owner._final_zonal_source_mask(f) for f in frames if getattr(f,'mesh_activity',None) is not None];events=[bool(m.any())for m in masks if isinstance(m,torch.Tensor)]
            trace.append(dict(input_sha=tsha(x),physical_frames=len(frames),event=any(events)))
        return out
    @functools.wraps(pred0)
    def predict(self,*args,**kw):
        out=pred0(self,*args,**kw)
        if self is owner:scores.append(dict(scores_sha=tsha(out),count=int(out.numel()),event=bool(owner.last_spike_nonzero),winner=int(out.argmax())))
        return out
    pin=digest();rp=rngpin();W=matrices();assert pin==OLD_PIN
    results=[];changes=[];memory_states=[];mem={256:PaletteMemory.initial(256),512:PaletteMemory.initial(512)};frozen=PaletteMemory.initial(256)
    cls.evaluation_context=ctx;cls.compute_clause_attractor_poles=poles;cls._present_language_window=present;lcls.predict=predict
    try:
        with core.evaluation_context():
            prototypes={}
            # Fixed native *source/entity* codes, never answer tokens.
            for value,source in (('high','quartz lamp'),('low','obsidian lamp')):
                v=torch.stack([core.get_vec64(t) for t in core.encode_text(source)]).sum(0);prototypes[value]=(v/v.norm()).detach().clone()
        assert digest()==pin and rngpin()==rp and matrices()==W
        theta=data_sha256(dict(prototypes=prototypes,gain=GAIN,source_names=('quartz lamp','obsidian lamp')))
        def memory_receipt(phase):
            for width,m in mem.items():
                current=m.interface.gate.issued.memory
                assert current.current() and current.content_current()
                pages=[dict(signal_sha=hashlib.sha256(p.signal).hexdigest(),bytes=len(p.signal),mode=p.mode,addresses=[s.key for s in p.slots],proofs=[s.proof for s in p.slots])for p in current.blocks]
                memory_states.append(dict(phase=phase,width=width,generation=current.generation,epoch=current.epoch,pages=pages,signal_bytes=sum(x['bytes']for x in pages)))
        def evidence(arm,subject,context,uncertain):
            if arm=='stock':return None
            m=frozen if arm=='frozen' else mem[512] if arm=='hd512' else mem[256]
            return m.read(subject,context,flat=(arm=='flat'),uncertain=uncertain)
        def trial(phase,group,prompt,target,arm,*,subject=None,context=None,uncertain=False,form=None):
            nonlocal active
            assert digest()==pin and rngpin()==rp and matrices()==W and data_sha256(dict(prototypes=prototypes,gain=GAIN,source_names=('quartz lamp','obsidian lamp')))==theta
            receipt=None if subject is None else evidence(arm,subject,context,uncertain);value=None if receipt is None else receipt['value'];active={'prompt':prompt,'arm':arm,'value':value,'receipt':receipt};applications.clear();trace.clear();scores.clear()
            start=int(core.chemistry.tick)
            with core.evaluation_context():
                resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks=int(core.chemistry.tick)-start
            active=None;assert digest()==pin and rngpin()==rp and matrices()==W;expected=core.encode_text(target) if target is not None else None;actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));used=any(x['status']=='applied' for x in applications)
            if value is None:assert not used
            row=dict(phase=phase,group=group,subject=subject,context=context,form=form,source=hashlib.sha256(prompt.encode()).hexdigest(),arm=arm,source_receipt=receipt,cue_applied=used,applications=list(applications),window_trace=list(trace),score_trace=list(scores),target=expected,actual=actual,eos=eos,correct=expected is not None and actual==expected and eos,content_exact=expected is not None and actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks)
            results.append(row);print(phase,group,subject,context,arm,used,row['content_exact'],eos,row['finish'],ticks,flush=True)
        def old_panel(phase):
            for group,rows in [('old',OLD+OLD_HELD),('A',A),('B',B)]:
                for prompt,target in rows:trial(phase,group,prompt,target,'stock')
        def new_panel(phase):
            # Separate scoring manifest from all memory and cue calls.
            expected={('amber','visible'):('white' if phase=='acquire' else 'black'),('jade','visible'):('black' if phase=='acquire' else None),('amber','infrared'):'black',('onyx','visible'):'white'}
            for (s,c),target in expected.items():
                for f,template in enumerate(FORMS):
                    for arm in ARMS:trial(phase,'new',template.format(s,c),target,arm,subject=s,context=c,form=f)
            for arm in ARMS:
                trial(phase,'negative',FORMS[0].format('amber','ultraviolet'),None,arm,subject='amber',context='ultraviolet',form=0)
                trial(phase,'negative','If the amber lamp in visible light were known, what color would it be?',None,arm,subject='amber',context='visible',uncertain=True,form=1)
        memory_receipt('initial');old_panel('initial')
        for s,c,level,_ in ACQUIRE:
            template=FORMS[0];ghost='white' if level==56 else 'black'
            for arm in ('stock','hd256','hd512','flat','frozen','sham'):trial('initial','new',template.format(s,c),ghost,arm,subject=s,context=c,form=0)
        for width,m in mem.items():changes.append(dict(width=width,phase='acquire',receipt=asdict(m.writes(ACQUIRE))))
        memory_receipt('acquire');new_panel('acquire');old_panel('acquire')
        for width,m in mem.items():changes.append(dict(width=width,phase='revise',receipt=asdict(m.writes(REVISE))));changes.append(dict(width=width,phase='revoke',receipt=asdict(m.revoke_one('jade','visible'))))
        memory_receipt('revise_revoke');new_panel('revise');old_panel('revise')
        for width,m in mem.items():changes.append(dict(width=width,phase='conflict',receipt=asdict(m.conflict('onyx','visible',8))))
        memory_receipt('conflict')
        for f,template in enumerate(FORMS):
            for arm in ARMS:trial('conflict','negative',template.format('onyx','visible'),None,arm,subject='onyx',context='visible',form=f)
        assert all(c['receipt']['status']=='source_and_memory_current' for c in changes)
        assert digest()==pin and rngpin()==rp and matrices()==W
        return dict(scope='exposed HKB source-attested palette geometry -> native frozen cue diagnostic; no autonomous parser or logit injection',seed=SEED,runtime=SOURCE,source_inventory=CONSUMERS,theta_sha=theta,source_prototypes={k:tsha(v) for k,v in prototypes.items()},native_state_pin=pin,global_matrix_sha=W,global_matrix_exact=True,physical_ticks=sum(r['physical_ticks'] for r in results),changes=changes,memory_states=memory_states,results=results)
    finally:active=None;cls.evaluation_context=ctx0;cls.compute_clause_attractor_poles=pole0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()


def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert runtime_package_sha256(a.root)==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();manifest_verify(a.root)
    q=json.loads(a.qualification.read_text());assert q['qualification'] and q['runtime']==list(SOURCE) and q['loaded_pin']==q['old_state_pin']==OLD_PIN and q['seed']==SEED and q['scores']=={'old':6,'monitor':6,'confirmation':5};assert sha(a.checkpoint)==CHECKPOINT_SHA
    for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);core=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==SEED and obj['pin']==OLD_PIN;core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
        result=run(core,torch);saved_json(a.out,result)
    finally:core.close()
if __name__=='__main__':main()
