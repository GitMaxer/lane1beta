#!/usr/bin/env python3
"""Prospectively fixed seed2039 pilot32; native read-only observation.
Source checkout supplied via PYTHONPATH; never loads checkpoints or target cues.
Fresh owner does not establish language learning. Strict 96 cases, three modes;
8 physical ticks/case hard cap, 768 overall, 900s hard cap. No retry.
"""
import argparse, base64, hashlib, itertools, json, os, random, threading, time
from pathlib import Path
from contextlib import contextmanager, ExitStack
from functools import wraps
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase, _observe_raw_eos, _validate_observed_rollout
from tools.probes.native_full_vocab_retention import digest, check_vocab, source_identity, verify_source_identity, LOCAL_ASSET_SHA
SOURCE='d38140d2c00120418adea1d28f78d38e978c596c'
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
MODES=('native','consistent','angle_control')
SEED=2039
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
                                    (life,'tick',tickwrap),(life,'_update_hippocampus',hipwrap),(core,'_language_token_distribution',dwrap)):
                    stack.enter_context(wrap(obj,name,dec))
                receipts=stack.enter_context(_observe_raw_eos(core,strict=True,recovery_cap=0))
                result=core.pure_neural_generate_response(case.prompt,max_tokens=1,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False,query_preparation_mode=mode)
                end=int(core.chemistry.tick)
                strict=_validate_observed_rollout(core,case,result,receipts,start_tick=start,end_tick=end,
                    max_tokens=1,recovery_cap=0,release_adaptation=False)
            if len(rec['ticks'])!=end-start or len(rec['query'])!=1 or len(rec['dist'])!=1:raise RuntimeError('native receipts incomplete')
            rec.update(status='PASS',strict=strict,decision_ids=result['selected_decoder_decision_token_ids'],
                        surface_ids=result['selected_surface_token_ids'],finish=result['generation_finish_reason'])
    except TickCap:
        rec.update(status='ABSTAIN_TICK_CAP')
    after=state(core)
    if before!=after:raise RuntimeError('complete owner/queue/global RNG/clock restore mismatch')
    rec['restored_exact']=True;return rec

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--plan-only',action='store_true');p.add_argument('--execute-fresh-native',action='store_true')
    a=p.parse_args()
    if a.plan_only:
        print(json.dumps([{'case':x[0].case_id,'prompt':x[0].prompt,'factors':x[1]} for x in inventory()],indent=2));return
    if not a.execute_fresh_native:raise ValueError('explicit fresh native authorization required')
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    assert mem()>=START
    s=source_identity()
    if s['source_checkout_sha']!=SOURCE or s['source_checkout_tracked_dirty'] is not False or s['runtime_source_sha256']!=RUNTIME:raise RuntimeError('wrong source')
    for n,h in LOCAL_ASSET_SHA.items():
        if hashlib.sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('asset mismatch')
    a.out.mkdir(parents=True,exist_ok=False)
    threading.Thread(target=guard,args=(start,),daemon=True).start()
    core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    ids=tuple(range(50257));core.spiking_language_loop.ensure_tokens(ids)
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    check_vocab(core,ids)
    if core.life.training_active:raise RuntimeError('fresh native owner training active')
    initial=state(core);used=0;rows=0
    with (a.out/'native.jsonl').open('x') as raw:
        def emit(o):raw.write(json.dumps(o,separators=(',',':'))+'\n');raw.flush()
        emit(dict(stage='start',source=s,initial_owner=initial,seed=SEED,mode_order=MODES,scope='fresh untrained, no native learning claim'))
        with ExternalEvaluationBackupCache() as cache:
            for mode in MODES:
                for case,factors in inventory():
                    observation=observe(core,mode,ids,case,cache)
                    used+=len(observation['ticks']);rows+=1
                    if used>768:raise RuntimeError('physical budget exceeded')
                    emit(dict(stage='row',case_id=case.case_id,prompt=case.prompt,factors=factors,mode=mode,**observation))
                    print(mode,case.case_id,observation['status'],len(observation['ticks']),flush=True)
        if state(core)!=initial:raise RuntimeError('terminal owner drift')
        verify_source_identity(s,source_identity())
        emit(dict(stage='terminal',rows=rows,physical_ticks=used,exact_restore=True,source=s,elapsed=time.monotonic()-start))
    print('PASS',rows,used,flush=True)
if __name__=='__main__':main()
