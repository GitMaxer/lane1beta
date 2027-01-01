"""Controlled changing-mask actual native PreparedSession parity.
Reuses *only* exact persisted trained owners 13843/13853, no training or
semantic selection claim. Common predetermined bridge schedule and current
chemistry-derived rank weights, source h immutable. Same actual read path.
"""
from __future__ import annotations
import argparse,json,lzma
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from collections import Counter
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
from .native_query_session import (FixedQueryProvider,observe_lifecycle,compare_pair,base,Geometry,corpus_plan,scoped,K,WIDTH,OperatorKernel,build_reader,KnowledgeFrame,pack,sha,blob,INTEGRATED_BLOB,FLAT_BLOB,PLAN,MODES,MAX_TOKENS,summarize,req,data_sha256,run_native_generation_probe)
from .native_operator_checkpoint import file_pin

SEEDS=(13843,13853)
# One nonbridge page remains selected, two bridge pages rotate across four
# immutable bridge pages. The mask is controlled by physical token position,
# independent of g, observed outcome, lexical token ID and source semantics.
MASKS=((0,3,4),(0,4,5),(0,5,7),(0,7,3))
N_CASES=6

def controlled_mask(pos):
    req(type(pos) is int and pos>=0,'actual nonnegative native position')
    return np.asarray(MASKS[pos%len(MASKS)],dtype=np.int64)

class ChangingMaskProvider(FixedQueryProvider):
    def _uncached_bridge(self,frame,g):
        self.bridge_reads+=1;tick=int(self.core.chemistry.tick);pos=self.dist_pos
        req(self.case_active and self.onsets==1 and pos is not None and not self.unknown_after_read,'reference bridge outside qualified physical lifecycle')
        req(frame.identity==self.expected_frame,'reference source mismatch')
        z=self.reader.prepared.read(frame,g,trace=False)
        self.cache_events.append(dict(pos=pos,tick=tick,status='reference',setup_ns=0,selected=z.selected,
            page_hits=0,page_misses=len(z.selected),products=z.costs.products,memory_macs=z.costs.memory_macs,payload=0,
            frame_identity=frame.identity,output_sha=sha(z.values),bridge_g=np.asarray(g).tolist()))
        return z
    def _bridge(self,frame,g):
        z=super()._bridge(frame,g)
        self.cache_events[-1]['bridge_g']=np.asarray(g).tolist()
        return z
    def read(self,frame,atp,ado,pos):
        req(not self.training and self.case_active,'changing-mask is held mechanical only')
        req(self.dist_pos==pos and type(pos) is int,'actual distribution position')
        pin=frame.digest
        source_idx,g=self.reader.gate.route(frame,K,energy=atp,ado=ado)
        idx=controlled_mask(pos);g0=np.asarray(g).copy()
        # Common strong prepared arithmetic; only bridge implementation varies.
        res,used_idx,g,cost=self.reader.read_selected(frame,idx,g,bridge_read=self._bridge if self.cache_mode else self._uncached_bridge)
        req(np.array_equal(used_idx,idx)and np.array_equal(g,g0)and frame.digest==pin,'controlled mask changed g/source frame')
        return res,dict(pages=used_idx.tolist(),g=g.tolist(),source_pages=np.asarray(source_idx).tolist(),control_mask=idx.tolist(),
                        plan=PLAN,operator_bytes=self.nbytes,operator_cost=asdict(cost))

def changing_audit(record):
    def read_rows(arm):return [r for r in arm['logs']if r['kind']=='post_read']
    a,b=read_rows(record['arms']['reference']),read_rows(record['arms']['cache'])
    req(len(a)==len(b)>0,'actual controlled physical reads required')
    req(all(r['pages']==list(MASKS[int(r['pos'])%len(MASKS)])for r in a+b),'actual controlled mask schedule missing')
    req(len({r['frame']for r in a+b})==1,'h/source frame changed within physical query')
    aa=record['arms']['reference']['lifecycle']['cache_events'];bb=record['arms']['cache']['lifecycle']['cache_events']
    req(len(aa)==len(bb)==len(a),'every actual controlled read has one bridge')
    req(all(x['selected']==y['selected'] and x['bridge_g']==y['bridge_g'] and x['output_sha']==y['output_sha']for x,y in zip(aa,bb)),'actual bridge selected/g/output mismatch')
    req(all(x['status']=='session' for x in bb),'unexpected cache refusal on qualified fixed owner lifecycle')
    pairs=list(zip(a,a[1:]));changed=sum(x['pages']!=y['pages']for x,y in pairs);g_changed=sum(x['g']!=y['g']for x,y in pairs)
    req(changed==len(pairs),'controlled schedule failed to change selected mask at actual adjacent read')
    return dict(actual_reads=len(a),adjacent=len(pairs),changed_masks=changed,changed_g=g_changed,source_unchanged=True,bridge_exact=True,
                cache_hits=sum(r['page_hits']for r in bb),cache_misses=sum(r['page_misses']for r in bb),payload_peak=max(r['payload']for r in bb))

def run(seed,assets,checkpoint,priorpath,outpath):
    req(seed in SEEDS,'predeclared persisted owner only')
    req(not outpath.exists(),'one-shot evidence path already exists')
    result=dict(seed=seed,status='preflight',scope='controlled changing actual selected-page mask, exact cached/uncached physical equivalence only',plan=PLAN,
        controlled_masks=MASKS,planned_cases=N_CASES,new_training_ticks=0,new_eval_ticks=0,cases=[],parity=[],prior_evidence_sha256=file_pin(priorpath),
        source_pins={x.name:file_pin(x)for x in Path(__file__).parent.glob('*.py')if x.name in ('native_query_changing_mask.py','native_query_session.py','native_operator.py','native_operator_bank.py','query_session.py','prepared.py','engine.py','tensor_sketch.py','phasors.py','benchmark_query_session.py','native_event_sidecar_speed.py','native_operator_checkpoint.py')})
    def save():
        temp=outpath.with_suffix('.tmp');temp.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=3));temp.replace(outpath)
    save();core=None
    try:
        prior=json.loads(lzma.decompress(priorpath.read_bytes()))
        req(prior['seed']==seed and prior['status']=='complete' and prior['rollback_exact'] and prior['persisted_owner']['restored_exact'],'trusted prior exact native qualified owner')
        req(file_pin(checkpoint)==prior['persisted_owner']['file_sha256'] and checkpoint.stat().st_size==prior['persisted_owner']['file_bytes'],'persisted checkpoint exact file pin')
        req(blob(integrated.__file__)==INTEGRATED_BLOB and blob(flat.__file__)==FLAT_BLOB and prior['runtime_blobs']==dict(integrated=INTEGRATED_BLOB,flat=FLAT_BLOB),'exact prior runtime blobs')
        core=base.make_core(seed,assets);geo=Geometry(seed+12150)
        rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB=corpus_plan(core,seed,compact=True)
        req(json.loads(json.dumps(prov))==prior['source'] and list(words)==prior['words'],'exact prior source/codebook inventory')
        allpanel=tuple([c for c in casesA if c.family_id=='fit_rephrase'][:3]+[c for c in casesA if c.family_id=='novel_combo'])
        req(json.loads(json.dumps([asdict(c)for c in allpanel]))==prior['panel'],'exact original predeclared panel')
        panel=tuple(c for c in allpanel if c.family_id=='novel_combo')[:N_CASES]
        req(len(panel)==N_CASES,'six first prospective held source cases');result['panel']=[asdict(c)for c in panel]
        frames_by_key={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows}
        frames={base.prompt(r,k):frames_by_key[tuple(r['key'])]for r in rows for k in (0,1)}
        reader=build_reader(OperatorKernel(geo,seed+278),'A',PLAN,rows,frames_by_key)
        provider=ChangingMaskProvider(core,reader)
        basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
        sham=np.linalg.qr(np.random.default_rng(seed+283).normal(size=(64,64)))[0]
        core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False)
        for r in a_train+a_held:
            for form in (0,1):
                for i in core.encode_text(base.prompt(r,form)):core.get_vec64(i)
        # Trusted, exact SHA-verified, self-created local checkpoint; no reconstruction/training.
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        learned=prior['learned_pin'];req(data_sha256(payload)==learned,'checkpoint logical tree mismatch')
        core.load_runtime_state(payload,remove_missing_attributes=True,_transactional=False);del payload
        req(data_sha256(core.export_runtime_state())==learned,'persisted exact trained owner restore failed')
        req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete registered native vocabulary')
        result.update(learned_pin=learned,persisted_owner=prior['persisted_owner'],restored_prior_exact=True,runtime_blobs=prior['runtime_blobs'],source=prov,words=list(words))
        provider.begin_eval();result['model_registration_ns']=provider.enable_frozen_model()
        result['model_generation_digest']=provider.handle.generation.content_digest;result['page_weight_hashes']=[sha(x.memory)for x in reader.prepared._pages]
        req(result['model_generation_digest']==prior['model_generation_digest'] and result['page_weight_hashes']==prior['page_weight_hashes'],'exact prior frozen reader generation/page weights')
        result['status']='evaluating';save();print(seed,'exact owner and reader restored',flush=True)
        for i,case in enumerate(panel):
            order=MODES if i%2==0 else MODES[::-1];record=dict(case_id=case.case_id,prompt=case.prompt,family=case.family_id,order=list(order),arms={})
            for mode in order:
                req(data_sha256(core.export_runtime_state())==learned,'same exact owner before physical case')
                logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]};obs=[]
                provider.begin_case(case.prompt,KnowledgeFrame(frames[case.prompt].h).identity,mode=='cache')
                try:
                    with observe_lifecycle(core,provider,obs):
                        with scoped(core,provider,frames,basis,'post',logs,timing,sham):
                            out=run_native_generation_probe(core,[case],max_tokens=MAX_TOKENS,max_physical_ticks=256,max_seconds=180.,release_adaptation=False)
                    life=provider.end_case();req(life['cache_closed'],'cache not closed')
                    req(data_sha256(core.export_runtime_state())==learned,'exact trained owner rollback after case')
                    req(sum(timing['physical_ticks'])==out['physical_ticks'],'actual eval physical ledger mismatch')
                    result['new_eval_ticks']+=out['physical_ticks'];record['arms'][mode]=dict(result=out,observations=obs,logs=logs,timing=timing,lifecycle=life,rollback_exact=True)
                except BaseException:
                    life=provider.end_case();used=sum(timing['physical_ticks']);result['attempted_eval_ticks_unverified']=result.get('attempted_eval_ticks_unverified',0)+used
                    record['arms'][mode]=dict(status='refused',observations=obs,logs=logs,timing=timing,lifecycle=life,attempted_physical_ticks_unverified=used)
                    result['cases'].append(record);save();raise
            try:
                parity=compare_pair(record['arms']['reference'],record['arms']['cache']);audit=changing_audit(record)
            except BaseException as e:
                record['parity_error']=type(e).__name__+': '+str(e);result['cases'].append(record);save();raise
            record['parity']=parity;record['controlled_audit']=audit
            for o in record['arms']['cache']['observations']:
                if o['score']is not None:o['score'].pop('data',None)
            result['cases'].append(record);result['parity'].append(parity);save();print(seed,i,case.case_id,audit,flush=True)
        req(data_sha256(core.export_runtime_state())==learned,'final exact prior owner rollback')
        req(sum(c['controlled_audit']['changed_masks']for c in result['cases'])>0,'no actual changing mask exposure')
        result.update(status='complete',rollback_exact=True);save();return result
    except BaseException as e:
        result.update(status='refused',error=type(e).__name__+': '+str(e));save();raise
    finally:
        if core is not None:core.close()


def concise(p):
    s=summarize(p);s.update(controlled_audits=[c.get('controlled_audit')for c in p['cases']],restored_prior_exact=p.get('restored_prior_exact',False),rollback_exact=p.get('rollback_exact',False),error=p.get('error'))
    for mode in MODES:
        rows=[r for c in p['cases']for r in c['arms'].get(mode,{}).get('logs',[])if r['kind']=='post_read'];s['arms'][mode]['work']={k:sum(r['operator_cost'][k]for r in rows)for k in ('products','memory_macs','fold_additions')}
    return s

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True,choices=SEEDS);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    try:run(a.seed,a.assets,a.checkpoint,a.prior,a.out)
    finally:
        if a.out.exists():a.out.with_suffix('.summary.json').write_text(json.dumps(concise(json.loads(lzma.decompress(a.out.read_bytes()))),indent=2,allow_nan=False))
