#!/usr/bin/env python3
"""Acquired A1913 read-only observer. Existing restore is exclusively external.
Recovery1/release=True fixed; upstream pilot code preserved unchanged.
"""
import argparse, base64, hashlib, itertools, json, os, random, threading, time, math
from pathlib import Path
from contextlib import contextmanager, ExitStack
from functools import wraps
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase, _observe_raw_eos, _validate_observed_rollout
from tools.probes.native_full_vocab_retention import digest, check_vocab, source_identity, verify_source_identity, LOCAL_ASSET_SHA
SOURCE='4a90e8c7b425255d85179cfa040935467e4bf47c'
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
MODES=('native','consistent','angle_control')
SEED=1913
CAP=1258291
FLOOR=1572864
START=5033165

def inventory():
    rows=[]
    for fam,ns in enumerate((('Marta','Anton'),('Nora','Pavel'))):
        for s,o,r,c in itertools.product(range(2),repeat=4):
            giver,receiver=ns if s==0 else ns[::-1]
            if c==0:
                statement=(f'{giver} gave a coin to {receiver}.' if o==0 else f'{receiver} was given a coin by {giver}.')
                question=('Who gave the coin?' if r==0 else 'Who received the coin?')
            else:
                statement=(f'{giver} handed a token over to {receiver}.' if o==0 else f'{receiver} was handed a token by {giver}.')
                question=('Name the person handing it over.' if r==0 else 'Name the person accepting it.')
            case=GenerationCase(f'{fam}-{s}{o}{r}{c}',str(fam),statement+' '+question,(giver if r==0 else receiver,))
            rows.append((case,dict(family=fam,assignment=s,order=o,role=r,context=c)))
    assert len(rows)==len({x[0].prompt for x in rows})==32
    return rows

@contextmanager
def wrap(obj,name,decor):
    old=getattr(obj,name); had=name in vars(obj); prior=vars(obj).get(name)
    new=decor(old);setattr(obj,name,new)
    try:yield
    finally:
        if vars(obj).get(name) is not new:raise RuntimeError('observer replaced: '+name)
        if had:setattr(obj,name,prior)
        else:delattr(obj,name)

def pack(t):
    if t is None:return None
    if not isinstance(t,torch.Tensor) or t.layout!=torch.strided:raise TypeError('not dense native tensor')
    a=t.detach().cpu().contiguous()
    if a.is_floating_point() and not bool(torch.isfinite(a).all()):raise ValueError('nonfinite actual tensor')
    b=a.numpy().tobytes()
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(b).hexdigest(),
                bytes_b64=base64.b64encode(b).decode())

def state(core):
    np_state=np.random.get_state()
    np_sha=hashlib.sha256(np_state[0].encode()+np_state[1].tobytes()+repr(np_state[2:]).encode()).hexdigest()
    return {'native':digest(core),'queue':data_sha256(core.life.replay),
            'torch_rng':data_sha256(torch.get_rng_state()),
            'np_rng':np_sha,
            'python_rng':hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
            'clock':int(core.chemistry.tick)}

def mem():
    with open('/proc/meminfo') as f:return int(next(l for l in f if l.startswith('MemAvailable:')).split()[1])
def rss():
    with open('/proc/self/status') as f:return int(next(l for l in f if l.startswith('VmRSS:')).split()[1])

def guard(start):
    while True:
        if rss()>=CAP or mem()<FLOOR or time.monotonic()-start>=900:
            print('FAIL RESOURCE STOP',rss(),mem(),flush=True);os._exit(75)
        time.sleep(.2)

class TickCap(RuntimeError):pass

def observe(core, mode, ids, case, cache):
    rec={'query':[],'prep':[],'ticks':[],'hippo':[],'dist':[]}
    life=core.life
    hip=life.hippo.episodic
    weights={name:getattr(hip,name).detach().clone() for name in ('w_dg_ca3','w_ca3','w_ca3_assoc','w_ca3_seq')}
    pins={name:pack(w)['sha256'] for name,w in weights.items()}
    rec['component']={'weight_pins':pins,'projection':[],'retrieve':[],'modality':[],'dual':[]}
    def check_weights():
        for name,w in weights.items():
            if not torch.equal(getattr(hip,name),w):raise RuntimeError('native CA3 weight changed during read-only observation')
    def dgwrap(orig):
        @wraps(orig)
        def f(dg):
            check_weights()
            native=orig(dg)
            k=min(dg.shape[-1],max(1,int(hip.cfg.dg_sparsity*hip.cfg.n_dg)))
            v,ix=dg.topk(k,dim=-1)
            mirror=(weights['w_dg_ca3'][:,ix]*v.unsqueeze(0)).sum(dim=-1).movedim(0,-1)
            if not torch.equal(native,mirror):raise RuntimeError('detached DG projection parity mismatch')
            rec['component']['projection'].append(dict(tick=int(core.chemistry.tick),dg=pack(dg),projection=pack(native),indices=pack(ix)))
            check_weights();return native
        return f
    def retrievewrap(orig):
        @wraps(orig)
        def f(cue,cue_gain=.1):
            check_weights()
            ach=float(getattr(hip,'_ach',1.0));ado=float(getattr(hip,'adenosine',0.0))
            tick_n=int(hip.tick_n);gamma=float(hip.gamma_slot_ms)
            theta=math.sin(2.0*math.pi*7.0*(tick_n*gamma)*1e-3)
            n=max(2,int(hip.cfg.ca3_steps*(1.5-.5*ach+.5*(.5*(1.-theta)))*(1.+.5*ado)))
            native=orig(cue,cue_gain)
            a=cue.clone();assoc=cue@weights['w_ca3_assoc'].t();steps=[]
            for _ in range(n):
                recurrent=a@weights['w_ca3'].t();seq=a@weights['w_ca3_seq'].t()
                drive=2.0*recurrent+.35*seq+2.0*assoc+cue_gain*cue
                a=torch.tanh(drive)
                steps.append(dict(rec=pack(recurrent),seq=pack(seq),drive=pack(drive),a=pack(a)))
            hard=(a>0).float()
            if not torch.equal(native,hard):raise RuntimeError('detached recurrence hard output mismatch')
            rr=float(recurrent.pow(2).mean().sqrt());sr=float(seq.pow(2).mean().sqrt());cr=float(cue.pow(2).mean().sqrt());ar=float(assoc.pow(2).mean().sqrt());cb=abs(cue_gain)*cr
            total=rr+cb+ar+.35*sr
            metrics={'recurrent_drive_rms':round(rr,6),'assoc_drive_rms':round(ar,6),'sequence_drive_rms':round(.35*sr,6),'cue_bias_rms':round(cb,6),'attractor_share':round(rr/total,4) if total>0 else 0.0,'n_steps':n}
            if metrics!=hip.last_ca3_metrics:raise RuntimeError('detached recurrence metric mismatch')
            rec['component']['retrieve'].append(dict(tick=int(core.chemistry.tick),cue=pack(cue),assoc=pack(assoc),steps=steps,hard=pack(native),ach=ach,ado=ado,tick_n=tick_n,gamma_slot_ms=gamma,cue_gain=float(cue_gain),metrics=metrics))
            check_weights();return native
        return f
    def modalitywrap(orig):
        @wraps(orig)
        def f(*a,**k):
            native=orig(*a,**k)
            rec['component']['modality'].append(dict(tick=int(core.chemistry.tick),codes=[list(x) for x in native]))
            return native
        return f
    def qwrap(orig):
        @wraps(orig)
        def f(*a,**k):
            raw=a[1] if len(a)>1 else k['q_raw']
            pin=pack(raw)
            requested=k.get('query_preparation_mode','native')
            if requested!=mode:raise RuntimeError('wrong forwarded mode')
            q,poles,first=orig(*a,**k)
            rec['query'].append(dict(raw=pin,chosen=pack(q),poles=[pack(p) for p in poles],
                effective=mode if mode=='native' or len(poles)==1 else 'native_multi_pole_fallback'))
            return q,poles,first
        return f
    def prepwrap(orig):
        @wraps(orig)
        def f(*a,**k):
            q=a[0] if a else k['q_vec'];p=a[1] if len(a)>1 else k['clause_poles']
            row=dict(query=pack(q),poles=[pack(v) for v in p],before=int(core.chemistry.tick))
            y=orig(*a,**k);row['after']=int(core.chemistry.tick);rec['prep'].append(row);return y
        return f
    def tickwrap(orig):
        @wraps(orig)
        def f(*a,**k):
            if (a[0] if a else k.get('core')) is not core:raise RuntimeError('wrong native owner')
            if len(rec['ticks'])>=8:raise TickCap('preregistered cap before ninth tick')
            before=int(core.chemistry.tick);y=orig(*a,**k);after=int(core.chemistry.tick)
            frames=y.zone_event_frames
            if after!=before+1 or len(frames)!=1 or frames[0].tick_id!=after:raise RuntimeError('native tick mismatch')
            fr=frames[0]
            if core.moe_cortex.global_clock_tick!=after:raise RuntimeError('cortex clock mismatch')
            mask=core.spiking_language_loop._final_zonal_source_mask(fr)
            rec['ticks'].append(dict(tick=after,active=list(fr.active_zone_ids),
                router=pack(fr.router_input),afferents=pack(fr.zone_afferents),spikes=pack(fr.spikes_by_zone),
                mesh=pack(fr.mesh_activity),final_source=pack(fr.mesh_final_source),
                final_zonal_event=bool(mask.any()) if isinstance(mask,torch.Tensor) else None))
            return y
        return f
    def hipwrap(orig):
        @wraps(orig)
        def f(*a,**k):
            relay=a[1] if len(a)>1 else k['relay'];pin=pack(relay)
            before=getattr(life,'_last_hippo',None);y=orig(*a,**k)
            after=getattr(life,'_last_hippo',None)
            if life.hippo is not None:
                if after is before or after is None:raise RuntimeError('missing current hippo return')
                h=after.hippo
                rec['hippo'].append(dict(tick=int(core.chemistry.tick),relay=pin,ec=pack(h.ec),dg=pack(h.dg),ca3=pack(h.ca3),ec_gated=pack(h.ec_gated)))
                rec['component']['dual'].append(dict(tick=int(core.chemistry.tick),predicted_next=pack(after.predicted_next),recalled_ids=list(after.recalled_episode_ids),recall_scores=list(after.recall_scores),theta=dict(after.theta)))
            return y
        return f
    def dwrap(orig):
        @wraps(orig)
        def f(*a,**k):
            query=a[0] if a else k['q_vec'];prefix=list(a[1] if len(a)>1 else k['prefix']);pos=int(a[2] if len(a)>2 else k['pos'])
            if pos!=0 or prefix:raise RuntimeError('not the predeclared onset')
            y=orig(*a,**k);tok,logits,physical,l5=y
            if tuple(tok)!=ids or logits.shape!=(len(ids),):raise RuntimeError('full vocab unavailable')
            loop=core.spiking_language_loop;event=bool(loop.last_spike_nonzero)
            read=loop.decoder_input(loop.last_features) if event else None
            if event:
                expected=(read.to(loop.w_projector)@loop.w_projector).to(logits)
                if not torch.equal(expected.reshape_as(logits),logits):raise RuntimeError('raw native score product not exact')
            rec['dist'].append(dict(query=pack(query),eventful=event,read=pack(read),
                scores=pack(logits),argmax=int(tok[int(logits.argmax())]),frame_ticks=[fr.tick_id for fr in physical.zone_event_frames]))
            return y
        return f
    before=state(core); result=None
    try:
        with core.evaluation_context(external_backup_cache=cache):
            start=int(core.chemistry.tick)
            with ExitStack() as stack:
                for obj,name,dec in ((core,'_prepare_language_query',qwrap),(core,'_prepare_language_sequence',prepwrap),
                                    (life,'tick',tickwrap),(life,'_update_hippocampus',hipwrap),(core,'_language_token_distribution',dwrap),
                                    (hip,'dg_to_ca3_sparse',dgwrap),(hip,'ca3_retrieve',retrievewrap),(hip,'modality_codes',modalitywrap)):
                    stack.enter_context(wrap(obj,name,dec))
                receipts=stack.enter_context(_observe_raw_eos(core,strict=True,recovery_cap=1))
                result=core.pure_neural_generate_response(case.prompt,max_tokens=1,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode=mode)
                end=int(core.chemistry.tick)
                strict=_validate_observed_rollout(core,case,result,receipts,start_tick=start,end_tick=end,
                    max_tokens=1,recovery_cap=1,release_adaptation=True)
            if len(rec['ticks'])!=end-start or len(rec['query'])!=1 or len(rec['dist'])!=1:raise RuntimeError('native receipts incomplete')
            if len(rec['component']['projection'])!=len(rec['ticks']) or len(rec['component']['retrieve'])!=len(rec['ticks']) or len(rec['component']['dual'])!=len(rec['ticks']):raise RuntimeError('CA3 physical observation path mismatch')
            for obs,proj,ret,h in zip(rec['ticks'],rec['component']['projection'],rec['component']['retrieve'],rec['hippo']):
                if not obs['tick']==proj['tick']==ret['tick']==h['tick'] or proj['dg']!=h['dg'] or ret['hard']!=h['ca3']:raise RuntimeError('CA3 physical join mismatch')
                # Actual source projection --> Relu --> actual ACh scale exactly.
                p=torch.frombuffer(bytearray(base64.b64decode(proj['projection']['bytes_b64'])),dtype=torch.float32).reshape(proj['projection']['shape'])
                q=torch.relu(p)*(0.5+0.5*float(torch.clamp(torch.tensor(ret['ach']),0.,1.)))
                if pack(q)!=ret['cue']:raise RuntimeError('native projection/cue mismatch')
            rec.update(status='PASS',strict=strict,strict_raw_receipts=receipts,decision_ids=result['selected_decoder_decision_token_ids'],
                        surface_ids=result['selected_surface_token_ids'],finish=result['generation_finish_reason'])
    except TickCap:
        rec.update(status='ABSTAIN_TICK_CAP')
    after=state(core)
    if before!=after:raise RuntimeError('complete owner/queue/global RNG/clock restore mismatch')
    rec['restored_exact']=True;rec['pre_owner']=before;rec['post_owner']=after;check_weights();return rec

