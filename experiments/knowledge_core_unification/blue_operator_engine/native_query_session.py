"""Actual frozen native query parity for generation-pinned PreparedSession.

One prospectively chosen compact A3 fixed-hybrid arm; no cache in training.
Every paired evaluation is one real generation probe case. Scoped loader
hooks invalidate cache on rollback, output/score/physical bytes compared.
"""
from __future__ import annotations
import argparse,contextlib,json,lzma,random
from functools import wraps
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,run_native_generation_probe,TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES
from .native_operator import corpus_plan,scoped,K,WIDTH
from .native_operator_bank import OperatorKernel,KernelReader
from .benchmark_query_session import build_reader
from .query_session import PreparedModelHandle,PreparedSession,StaleSession
from .engine import KnowledgeFrame
from .native_event_sidecar_speed import pack,sha,blob,INTEGRATED_BLOB,FLAT_BLOB
from .native_operator_checkpoint import persist_current_owner

SEED=13801
PLAN='hybrid'
WAVES=3
MAX_TOKENS=4
CACHE_BYTES=96
MODES=('reference','cache')


class FixedQueryProvider:
    """Fixed source-trained reader, no selector/readout feedback mutation."""
    def __init__(self,core,reader):
        self.core=core;self.reader=reader;self.nbytes=reader.nbytes
        self.training=False;self.case_active=False;self.cache_mode=False
        self.handle=None;self.session=None;self.epoch=object()
        self.prompt=None;self.expected_frame=None;self.last_pos=None;self.dist_pos=None
        self.onsets=0;self.unknown_after_read=False;self.cache_events=[];self.lifecycle_ns=0
        self.bridge_reads=0;self.load_events=[]
    def enable_frozen_model(self):
        t=perf_counter_ns();self.handle=PreparedModelHandle(self.reader.prepared,serial=1)
        return perf_counter_ns()-t
    def _close(self,reason,*,outside_reader=True):
        if self.session is not None:
            t=perf_counter_ns();self.session.close(reason);self.session=None
            if outside_reader:self.lifecycle_ns+=perf_counter_ns()-t
    def begin_case(self,prompt,frame_identity,cache):
        self._close('new case')
        self.case_active=True;self.cache_mode=bool(cache);self.prompt=prompt;self.expected_frame=frame_identity
        self.epoch=object();self.last_pos=None;self.dist_pos=None;self.onsets=0
        self.unknown_after_read=False;self.cache_events=[];self.lifecycle_ns=0;self.bridge_reads=0;self.load_events=[]
    def start_query(self):
        # Called by actual native prepare hook; case prompt comes from the
        # single case inventory, actual frame verified on every read.
        t=perf_counter_ns();self._close('actual query onset',outside_reader=False);self.epoch=object();self.last_pos=None
        if self.case_active:
            self.onsets+=1
            if self.onsets!=1:self.unknown_after_read=True
            self.lifecycle_ns+=perf_counter_ns()-t
    def on_restore(self,name):
        if not self.case_active:return
        before=self.session is not None
        self.load_events.append(dict(method=name,tick=int(self.core.chemistry.tick),after_bridge_reads=self.bridge_reads,session_open=before))
        if self.bridge_reads:
            self.unknown_after_read=True
        self._close('actual native rollback');self.epoch=object()
    def enter_distribution(self,pos):
        req(self.dist_pos is None,'nested actual token distribution')
        self.dist_pos=int(pos)
        if self.case_active and self.last_pos is not None and pos<=self.last_pos:
            self._close('nonmonotonic distribution position');self.unknown_after_read=True
        self.last_pos=int(pos)
    def exit_distribution(self):self.dist_pos=None
    def end_case(self):
        self._close('case finally');self.case_active=False;self.dist_pos=None
        return dict(onsets=self.onsets,bridge_reads=self.bridge_reads,cache_events=self.cache_events,
                    load_events=self.load_events,lifecycle_ns=self.lifecycle_ns,cache_closed=self.session is None)
    def _bridge(self,frame,g):
        self.bridge_reads+=1
        tick=int(self.core.chemistry.tick);pos=self.dist_pos
        reason=None
        if not self.case_active or self.onsets!=1 or pos is None:
            reason='query lifecycle not qualified'
        elif self.unknown_after_read:
            reason='unknown/rollback physical generation'
        elif self.handle is None or self.handle.generation._source is not self.reader.prepared:
            reason='model generation absent'
        elif frame.identity!=self.expected_frame:
            reason='source frame mismatch'
        if reason is None:
            try:
                if self.session is None:
                    t=perf_counter_ns()
                    self.session=PreparedSession(self.handle,self.core,self.epoch,self.prompt,frame,tick,
                        max_payload_bytes=CACHE_BYTES,cache_nodes=False,require_consecutive=False)
                    # Creation inside actual reader timing; not added again to
                    # lifecycle time outside timed read.
                    setup_ns=perf_counter_ns()-t
                else:setup_ns=0
                z=self.session.read(self.core,self.epoch,self.prompt,frame,g,tick,self.handle.generation)
                self.cache_events.append(dict(pos=pos,tick=tick,status='session',setup_ns=setup_ns,
                    selected=z.selected,page_hits=len(z.reused_pages),page_misses=len(z.evaluated_pages),
                    products=z.costs.products,memory_macs=z.costs.memory_macs,payload=z.cached_payload_bytes,
                    frame_identity=z.frame_identity,output_sha=sha(z.values)))
                return z
            except StaleSession as e:
                reason=str(e);self._close('stale session refused',outside_reader=False);self.unknown_after_read=True
        # Fail closed to full exact baseline on any unqualified reuse.
        z=self.reader.prepared.read(frame,g,trace=False)
        self.cache_events.append(dict(pos=pos,tick=tick,status='refused',reason=reason,
            selected=z.selected,page_hits=0,page_misses=len(z.selected),products=z.costs.products,
            memory_macs=z.costs.memory_macs,payload=0,frame_identity=z.frame_identity,output_sha=sha(z.values)))
        return z

    def read(self,frame,atp,ado,pos):
        idx,g=self.reader.gate.route(frame,K,energy=atp,ado=ado)
        # Native cache is strictly held/eval, never influence teacher feedback.
        if self.cache_mode and not self.training:
            if self.dist_pos!=pos:
                self._close('read outside qualified distribution',outside_reader=False);self.unknown_after_read=True
            res,idx,g,cost=self.reader.read_selected(frame,idx,g,bridge_read=self._bridge)
        else:
            res,idx,g,cost=self.reader.read_selected(frame,idx,g)
        return res,dict(pages=idx.tolist(),g=g.tolist(),plan=PLAN,operator_bytes=self.nbytes,operator_cost=asdict(cost))
    def finish(self,scores,eventful):pass
    def observe(self,target,native_result=None):pass
    def begin_eval(self):self.training=False
    def report(self):return {}


def array_pin(v):
    if not isinstance(v,torch.Tensor):return None
    a=v.detach().cpu().contiguous().numpy()
    return dict(shape=list(a.shape),dtype=a.dtype.str,sha256=sha(a))


def physical_frame(f):
    return dict(tick=int(f.tick_id),active_zone_ids=list(f.active_zone_ids),
        router=pack(f.router_input),spikes=pack(f.spikes_by_zone),mesh=pack(f.mesh_activity),
        final_source=pack(f.mesh_final_source),zone_weights=pack(f.zone_weights),
        chemistry=pack(f.chemistry.zone_state) if f.chemistry is not None else None)


@contextlib.contextmanager
def observe_lifecycle(core,provider,observations):
    """Class-scoped hooks filtered to the exact disposable core owner.
    The probe installs an instance wrapper above this distribution hook.
    No cache is held in native owner tree or across evaluation rollback.
    """
    C=type(core);changes=[]
    def install(name,fn):
        old=getattr(C,name);setattr(C,name,fn(old));changes.append((name,old))
    def loader(name):
        def factory(old):
            @wraps(old)
            def observed(self,*a,**kw):
                if self is core:provider.on_restore(name)
                return old(self,*a,**kw)
            return observed
        return factory
    for name in ('load_runtime_state','load_language_dynamic_state','load_language_branch_state',
                 '_restore_selected_beam_state','_restore_language_generation_transaction_state','_apply_runtime_state_snapshot'):
        if hasattr(C,name):install(name,loader(name))
    def distribution(old):
        @wraps(old)
        def observed(self,q_vec,prefix,pos,*a,**kw):
            if self is not core:return old(self,q_vec,prefix,pos,*a,**kw)
            provider.enter_distribution(pos)
            b=int(core.chemistry.tick);t=perf_counter_ns()
            try:
                tokens,logits,out,l5=old(self,q_vec,prefix,pos,*a,**kw)
                done=perf_counter_ns()
                # Capture genuine actual returned score bytes and physical
                # router/spikes once, independent of sidecar arithmetic.
                score=pack(logits)
                rows=[physical_frame(f) for f in out.zone_event_frames]
                observations.append(dict(pos=int(pos),prefix=list(prefix),clock_before=b,clock_after=int(core.chemistry.tick),
                    tokens_sha=data_sha256(list(tokens)),vocab_count=len(tokens),score=score,
                    eventful=bool(core.spiking_language_loop.last_spike_nonzero),l5=array_pin(l5),
                    frames=rows,combined=array_pin(out.combined_spikes),zone_spikes=array_pin(out.zone_spikes),
                    distribution_ns=done-t))
                return tokens,logits,out,l5
            finally:provider.exit_distribution()
        return observed
    install('_language_token_distribution',distribution)
    try:yield
    finally:
        for name,old in reversed(changes):setattr(C,name,old)


def compare_pair(a,b):
    req(a['result']['rows']==b['result']['rows'],'native raw token/EOS result mismatch')
    req(a['result']['physical_ticks']==b['result']['physical_ticks'],'native actual tick mismatch')
    aa,bb=a['observations'],b['observations']
    req(len(aa)==len(bb),'native distribution count mismatch')
    for x,y in zip(aa,bb):
        x1={k:v for k,v in x.items()if k!='distribution_ns'};y1={k:v for k,v in y.items()if k!='distribution_ns'}
        req(x1==y1,'native full score or actual physical frame bytes mismatch')
    def sem(logs):
        return [{k:v for k,v in r.items()if k not in ('reader_ns','operator_cost')} for r in logs]
    req(sem(a['logs'])==sem(b['logs']),'native operator resonance/transport/router/CA3 trace mismatch')
    return dict(distributions=len(aa),frames=sum(len(x['frames'])for x in aa),
        full_vocab_score_rows=sum(x['vocab_count']==50257 and x['score']['shape']==[50257] for x in aa),
        token_eos_exact=True,resonance_transport_exact=True,physical_exact=True,score_bytes_exact=True)


def run(assets,outpath,seed=SEED,checkpoint=None,resume=False,expected_learned_pin=None,verified_checkpoint=False):
    if verified_checkpoint and (checkpoint is None or resume or expected_learned_pin is not None):
        raise ValueError("fresh verified checkpoint must not import or compare any previous owner")
    req(blob(integrated.__file__)==INTEGRATED_BLOB and blob(flat.__file__)==FLAT_BLOB,'exact HMT14 runtime required')
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    result=dict(seed=seed,status='preflight',plan=PLAN,compact=True,a_waves=WAVES,new_training_ticks=0,
        new_eval_ticks=0,runtime_blobs=dict(integrated=INTEGRATED_BLOB,flat=FLAT_BLOB),cases=[],parity=[],
        scope='actual frozen single-path native generation parity, cache never fed to teacher',torch=torch.__version__,
        resumed_checkpoint=bool(resume),expected_learned_pin=expected_learned_pin)
    def save():
        tmp=outpath.with_suffix('.tmp')
        tmp.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=3));tmp.replace(outpath)
    save()
    try:
        rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB=corpus_plan(core,seed,compact=True)
        result['source']=prov;result['words']=words
        panel=tuple([c for c in casesA if c.family_id=='fit_rephrase'][:3]+[c for c in casesA if c.family_id=='novel_combo'])
        req(len(panel)==12,'declared 12-case compact panel')
        result['panel']=[asdict(c) for c in panel];save()
        frames_by_key={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
        frames={base.prompt(r,k):frames_by_key[tuple(r['key'])] for r in rows for k in (0,1)}
        kernel=OperatorKernel(geo,seed+278)
        reader=build_reader(kernel,'A',PLAN,rows,frames_by_key)
        provider=FixedQueryProvider(core,reader)
        basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
        sham=np.linalg.qr(np.random.default_rng(seed+283).normal(size=(64,64)))[0]
        core.spiking_language_loop.ensure_tokens(list(range(50257)))
        req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary')
        core.configure_online_learning(enabled=False)
        for r in a_train+a_held:
            for form in (0,1):
                ids=core.encode_text(base.prompt(r,form));target=core.encode_text(words[r['y']])
                req(len(target)==2 and not set(target)&set(ids),'target IDs absent from prompt')
                for i in ids:core.get_vec64(i)
        result['initial_pin']=data_sha256(core.export_runtime_state())
        cfg,shape,modules=PROFILES['fullwindow_bank']
        if resume:
            if checkpoint is None:raise ValueError('resume requires a trusted local trained checkpoint')
            payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
            req(payload['seed']==seed and payload['source_hash']==prov['input_hash'] and payload['runtime_blobs']==result['runtime_blobs'],
                'trained checkpoint source/runtime mismatch')
            core.load_runtime_state(payload['runtime'],remove_missing_attributes=True,_transactional=False)
            learned=data_sha256(core.export_runtime_state())
            req(learned==payload['learned_pin'],'trained checkpoint exact state restore failed')
            result['recorded_checkpoint_training_ticks']=int(payload['training_ticks'])
            result['train_waves']=[]
        else:
            logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
            t0=int(core.chemistry.tick);provider.training=True
            result.update(status='training',train_waves=[])
            try:
                with scoped(core,provider,frames,basis,'post',logs,timing,sham):
                    for wave in range(WAVES):
                        rr=np.random.default_rng(seed+500+wave)
                        schedule=[a_train[i]for _ in range(2)for i in rr.permutation(len(a_train))]
                        pairs=[TokenizedDialogPair('blue-query-session-source',core.encode_text(base.prompt(r,0)),core.encode_text(words[r['y']]))for r in schedule]
                        before=int(core.chemistry.tick)
                        w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                        result['new_training_ticks']=int(core.chemistry.tick)-t0
                        result['train_waves'].append(dict(wave=wave+1,lessons=len(pairs),ticks=int(core.chemistry.tick)-before,
                            weights={k:v for k,v in w.items()if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k)}))
                        save();print(seed,'train wave',wave+1,'ticks',result['new_training_ticks'],flush=True)
            finally:
                result['new_training_ticks']=int(core.chemistry.tick)-t0
            req(sum(timing['physical_ticks'])==result['new_training_ticks'],'training physical ledger mismatch')
            req(set(base.prompt(r,0)for r in a_train)<=set(x['prompt']for x in logs if x.get('kind')=='ca3_prepared'),'native training source routed')
            result['training_transport']=logs
            snapshot=core.export_runtime_state()
            learned=data_sha256(snapshot)
            result['learned_pin']=learned
            req(expected_learned_pin is None or learned==expected_learned_pin,'deterministic rebuild learned state differs from pinned prior attempt')
            if verified_checkpoint:
                # Same-run exact snapshot, verified file/logical tree and actual restore.
                del snapshot
                result['persisted_owner']=persist_current_owner(core,checkpoint)
                req(result['persisted_owner']['owner_pin']==learned,'persisted checkpoint learned owner mismatch')
                result['checkpoint_saved']=True;save()
            elif checkpoint is not None:
                # A trusted local disposable synthetic owner checkpoint,
                # not part of published result. Avoid retraining on any
                # later instrumentation failure.
                checkpoint=Path(checkpoint);tmp=checkpoint.with_suffix('.tmp')
                torch.save(dict(runtime=snapshot,seed=seed,source_hash=prov['input_hash'],runtime_blobs=result['runtime_blobs'],
                    learned_pin=learned,training_ticks=result['new_training_ticks']),tmp)
                tmp.replace(checkpoint)
                result['checkpoint_saved']=True
                del snapshot
        provider.begin_eval()
        result['learned_pin']=learned
        req(expected_learned_pin is None or learned==expected_learned_pin,'trained state pin mismatch')
        result['model_registration_ns']=provider.enable_frozen_model()
        result['model_generation_digest']=provider.handle.generation.content_digest
        result['page_weight_hashes']=[sha(x.memory)for x in reader.prepared._pages]
        # All nine compact novel held cases plus three prospectively ordered
        # fit rephrases; no selection on observed continuation/success.
        result['status']='evaluating';save()
        for i,case in enumerate(panel):
            order=MODES if i%2==0 else MODES[::-1]
            record=dict(case_id=case.case_id,prompt=case.prompt,family=case.family_id,order=list(order),arms={})
            for mode in order:
                req(data_sha256(core.export_runtime_state())==learned,'same trained owner before case')
                logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]};obs=[]
                provider.begin_case(case.prompt,KnowledgeFrame(frames[case.prompt].h).identity,mode=='cache')
                try:
                    with observe_lifecycle(core,provider,obs):
                        with scoped(core,provider,frames,basis,'post',logs,timing,sham):
                            out=run_native_generation_probe(core,[case],max_tokens=MAX_TOKENS,max_physical_ticks=256,max_seconds=180.,release_adaptation=False)
                    lifecycle=provider.end_case()
                    req(lifecycle['cache_closed'],'cache not closed after case')
                    req(data_sha256(core.export_runtime_state())==learned,'exact trained owner rollback after case')
                    req(sum(timing['physical_ticks'])==out['physical_ticks'],'actual eval physical ledger mismatch')
                    result['new_eval_ticks']+=out['physical_ticks']
                    record['arms'][mode]=dict(result=out,observations=obs,logs=logs,timing=timing,lifecycle=lifecycle,rollback_exact=True)
                except BaseException:
                    lifecycle=provider.end_case()
                    used=sum(timing['physical_ticks']);result['attempted_eval_ticks_unverified']=result.get('attempted_eval_ticks_unverified',0)+used
                    record['arms'][mode]=dict(status='refused',observations=obs,logs=logs,timing=timing,lifecycle=lifecycle,attempted_physical_ticks_unverified=used)
                    result['cases'].append(record);save();raise
            try:
                parity=compare_pair(record['arms']['reference'],record['arms']['cache'])
            except BaseException as e:
                record['parity_error']=type(e).__name__+': '+str(e)
                result['cases'].append(record);save();raise
            record['parity']=parity
            # Keep one full matched score byte artifact per distribution,
            # and cache-side observed SHA/shape/dtype; byte parity was
            # checked BEFORE deduplication, not reconstructed later.
            for o in record['arms']['cache']['observations']:
                if o['score'] is not None:o['score'].pop('data',None)
            result['cases'].append(record);result['parity'].append(parity);save()
            print(seed,'case',i,case.case_id,'ticks',result['new_eval_ticks'],'cache',[(x['page_hits'],x['page_misses'])for x in record['arms']['cache']['lifecycle']['cache_events']],flush=True)
        req(data_sha256(core.export_runtime_state())==learned,'final exact trained owner rollback')
        result.update(status='complete',rollback_exact=True)
        save();return result
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()


def summarize(result):
    arms={}
    for mode in MODES:
        reads=[];lifetimes=[];physical=[];rollers=[];query_cost=[]
        for c in result['cases']:
            if mode not in c['arms'] or 'result' not in c['arms'][mode]:continue
            z=c['arms'][mode];r=z['timing']['reader_ns'];p=z['timing']['physical_ns'];l=z['lifecycle']['lifecycle_ns']
            reads.extend(r);lifetimes.append(l);physical.extend(p);rollers.extend(z['lifecycle']['cache_events'])
            query_cost.append((sum(r)+l)/1000)
        arms[mode]=dict(reads=len(reads),reader_mean_us=float(np.mean(reads)/1000)if reads else None,
            reader_median_us=float(np.median(reads)/1000)if reads else None,
            reader_total_us=sum(reads)/1000,lifecycle_total_us=sum(lifetimes)/1000,
            reader_lifecycle_amortized_us=(sum(reads)+sum(lifetimes))/len(reads)/1000 if reads else None,
            query_reader_total_mean_us=float(np.mean(query_cost))if query_cost else None,
            physical_time_ms=sum(physical)/1e6,
            bridge_events=len(rollers),page_hits=sum(x['page_hits']for x in rollers),page_misses=sum(x['page_misses']for x in rollers),
            refused=sum(x['status']=='refused'for x in rollers),max_payload=max((x['payload']for x in rollers),default=0))
    return dict(seed=result['seed'],status=result['status'],training_ticks=result['new_training_ticks'],paired_eval_ticks=result['new_eval_ticks'],
        cases=len(result['cases']),parity=result['parity'],arms=arms,
        reference_outputs=[c['arms']['reference']['result']['rows'][0]['observed_output']for c in result['cases'] if 'result'in c['arms'].get('reference',{})])


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=Path(__file__).parent)
    p.add_argument('--checkpoint',type=Path,help='trusted local disposable trained owner checkpoint')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--expected-learned-pin')
    args=p.parse_args()
    out=args.folder/f'native_query_session_evidence_{SEED}.json.xz'
    try:r=run(args.assets,out,checkpoint=args.checkpoint,resume=args.resume,expected_learned_pin=args.expected_learned_pin)
    finally:
        if out.exists():
            r=json.loads(lzma.decompress(out.read_bytes()))
            (args.folder/'native_query_session_evidence_summary.json').write_text(json.dumps(summarize(r),indent=2,allow_nan=False))

if __name__=='__main__':main()
