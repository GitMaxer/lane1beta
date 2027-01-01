"""Actual disposable native owner provenance, score and checkpoint capture."""
from __future__ import annotations
import argparse,contextlib,dataclasses,gzip,hashlib,importlib.util,json,random,resource,shutil,threading,time
from pathlib import Path
import numpy as np
import psutil
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism import flat as fm,trainer_handoff as th
from sidecar import Codec,Sidecar,jam,sha
import compact,lifecycle,composite

PINS={'archive':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
      'flat':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30','trainer':'feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d',
      'p63':'1dc0e4fdc8ebc350e79d322dfd5c264da67417e82c38259c74beec22a5a4b575','p73':'c577045d24c2c69dd841897fbbdb89be112f56c9e1061bce85b8e0af279a18b6',
      'p88':'caf3a103786361cdb26b20644eb39b5f6003ae3568b9930292da6af9c2a29be8'}
COMMON='68afe63bb39dbf103883fd277a3244ce8cdf4de4'
SEED=2963
IDS=list(range(50257))


def require(c,m):
    if not c:raise RuntimeError(m)
def fsha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()


def measure(label,fn):
    proc=psutil.Process();stop=threading.Event();start_rss=proc.memory_info().rss;peak=[start_rss]
    def monitor():
        while not stop.wait(.02):peak[0]=max(peak[0],proc.memory_info().rss)
    t=threading.Thread(target=monitor,daemon=True);t.start();t0=time.perf_counter()
    try:out=fn()
    finally:stop.set();t.join()
    end=proc.memory_info().rss
    metrics={'stage':label,'seconds':time.perf_counter()-t0,'rss_start':start_rss,'rss_end':end,'rss_sampled_peak':max(peak[0],end),
             'process_ru_maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'sampled whole Python process RSS includes native allocations and mapped pages; not allocator-specific, 20ms sampling'}
    return out,metrics


def digest(core):return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
def state_summary(core):
    versions={};state=core.export_runtime_state(reuse_tensors=True,versions=versions);root=data_sha256(state);roots={k:data_sha256(v)for k,v in state.items()}
    require(all(t._version==v for t,v in versions.values()),'no tensor mutation during strict digest')
    records=list(core.language_memory_records)
    # Full exact native record dicts/literal UTC timestamps, no normalization.
    provenance=[{'index':i,'record':dict(r),'record_sha':data_sha256(r),'observed_at':r['observed_at']}for i,r in enumerate(records)]
    return {'strict_owner_sha':root,'roots':roots,'tick':int(core.chemistry.tick),'W_sha':data_sha256(core.spiking_language_loop.w_projector),
            'provenance':provenance,'records_sha':data_sha256(records),'runtime_version':state['runtime_version']}


def load_source_archive(path):
    require(fsha(path)==PINS['archive'],'pinned archive')
    for i,x in enumerate(json.load(gzip.open(path))['results']):
        if x['kind']=='replacement' and x['raw_guard']['rows'][0]['text']=='The doctor follows the pilot.':
            # Fixed second archived source and exact grammar from P63.
            rows=x['raw_guard']['rows'];require('guard' in rows[1]['text'],'fixed second archive source')
            return i,x['family'],rows
    raise RuntimeError('fixed archived source pair missing')


def p63_runner():
    spec=importlib.util.spec_from_file_location('p63_reference_for_p93',Path(lifecycle.__file__).with_name('run.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def make_core(root,assets,seed):
    dest=root/'data/gpt2';dest.mkdir(parents=True,exist_ok=False)
    for f in ('vocab.json','merges.txt'):shutil.copyfile(assets/f,dest/f)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    core.spiking_language_loop.ensure_tokens(IDS);core.life.cfg.language_full_window=True;core.life.cfg.validate_controls()
    require(core.life.cfg.ticks_per_token==4,'fixed physical frame')
    return core


def score_panel(core,prompts):
    rows=[];origin=digest(core)
    with ExternalEvaluationBackupCache()as ca:
        for prompt in prompts:
            trace=[];clock=int(core.chemistry.tick);name='_language_token_distribution';original=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
            def observer(*args,**kw):
                pos=int(args[2]if len(args)>2 else kw['pos']);prefix=list(args[1]if len(args)>1 else kw['prefix']);start=int(core.chemistry.tick)
                tokens,logits,out,l5=original(*args,**kw);end=int(core.chemistry.tick)
                require(tokens==IDS and tuple(logits.shape)==(50257,) and bool(torch.isfinite(logits).all()),'actual full ordered native score vector')
                raw=logits.detach().contiguous().numpy().tobytes();frames=[int(f.tick_id)for f in out.zone_event_frames]
                require(frames==list(range(start+1,end+1)),'actual full physical frame clock')
                trace.append({'position':pos,'prefix':prefix,'score_sha':sha(raw),'score_bytes':len(raw),'winner':int(logits.argmax()),'eventful':bool(core.spiking_language_loop.last_spike_nonzero),'tick_before':start,'tick_after':end,'frames':frames})
                return tokens,logits,out,l5
            with core.evaluation_context(strict_content=True,external_backup_cache=ca):
                setattr(core,name,observer)
                try:g=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,enable_multi_hop=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False,query_preparation_mode='native')
                finally:
                    if had:setattr(core,name,prior)
                    else:delattr(core,name)
                end=int(core.chemistry.tick)
                rows.append({'prompt':prompt,'clock':end-clock,'scores':trace,'decision_ids':g.get('selected_surface_token_ids'),'finish':g.get('generation_finish_reason'),
                             'observed_output':g.get('pure_weight_generated_response'),'learned_eos':g.get('stopped_by_learned_eos')})
            require(core.chemistry.tick==clock and digest(core)==origin,'strict physical owner restored after actual free probe')
    return rows


def capture(args):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for k,path in [('flat',Path(fm.__file__)),('trainer',Path(th.__file__)),('p63',Path(lifecycle.__file__)),('p73',Path(__import__('sidecar').__file__)),('p88',Path(composite.__file__))]:require(fsha(path)==PINS[k],k+' hash')
    idx,family,sources=load_source_archive(args.archive);out=args.out;out.mkdir(parents=True,exist_ok=False)
    metrics=[];core,m=measure('fresh_native_owner',lambda:make_core(out/'train-root',args.assets,SEED));metrics.append(m)
    rows=[];pairs=[];replies=['pilot','guard']
    for i in range(12):
        z=sources[i%2];ids=z['ids'];response=replies[i%2]
        require(core.encode_text(z['text'])==ids,'actual frozen archive BPE input')
        rid=core.encode_text(response);require(len(rid)==1,'fixed literal fixture response')
        p=TokenizedDialogPair(f'p93/checkpoint/observed/{i}',list(ids),rid,1.,split='train');pairs.append(p)
        rows.append({'source_index':i%2,'source':p.source_dataset,'pair_id':core._training_pair_id(p),'prompt':z['text'],'ids':list(ids),'archive_q_sha':z['q_sha'],'response':response,'response_ids':rid})
    tick=int(core.chemistry.tick)
    train,met=measure('actual_stock_training',lambda:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='native',mesh_recovery_extra_windows=0));metrics.append(met)
    require(len(core.language_memory_records)==12,'12 actual observed pair records')
    for i,(r,actual)in enumerate(zip(rows,core.language_memory_records)):
        require(actual['pair_id']==r['pair_id'] and actual['prompt']==r['prompt'] and actual['source']==r['source'] and actual['response']==r['response'],'actual stored provenance join')
        r['record_index']=i;r['record_sha']=data_sha256(actual);r['observed_at']=actual['observed_at']
    print('actual native train tick',core.chemistry.tick,'SLL updates',train['spiking_token_updates'],'records',len(rows),flush=True)
    prompts=[z['text']for z in sources]+['The unknown badge has no confirmed relation.']
    scores,met=measure('pre_checkpoint_free_full_vocab_panel',lambda:score_panel(core,prompts));metrics.append(met)
    summary=state_summary(core)
    # Independent detached P73 actual observed source evidence, no owner
    # authority from local scope. Preserve exact original source/text/IDs and
    # explicit join to actual pair record including observed_at in metadata.
    codec=Codec(args.assets/'vocab.json',args.assets/'merges.txt');attachments={'canonical':{},'compact':{}};source_meta=[]
    for i,r in enumerate(rows):
        side=Sidecar(codec,r['ids'],r['prompt'].encode(),'flat_prefix','p93-observed:'+r['pair_id'])
        name=f'observed_{i:02d}.bin';a=side.packet();b=compact.pack(side)
        source_meta.append({**r,'scope':side.scope,'packet_pin':side.packet_pin,'stream_sha':side.token_stream_sha,'content_sha':side.source_content_sha})
        attachments['canonical'][name]=a;attachments['compact'][name]=b
    # External role frame is source archive fixture, not data owned by native
    # Flat or fact/row authority. Use actual current owner's encoder read-only.
    d=sources[0];p63=p63_runner();frame=p63.parse(d['ids'],family);external_scope='p93-detached-ca3-archive:'+str(idx)
    ext=Sidecar(codec,d['ids'],d['text'].encode(),'flat_prefix',external_scope,'native_q',d['q_sha']);role_info={}
    for method,mode,kernel,role_mode in [('canonical','canonical_dense',composite.DenseKernelPin(),'delta'),('compact','compact_packed',lifecycle.Kernel(),'packed')]:
        role=lifecycle.RoleFrame(core.vsa_encoder,kernel,role_mode,external_scope,d['ids'],frame)
        packet,ticket,na,nb=composite.build(ext,role,mode);s,r=composite.restore(codec,core.vsa_encoder,kernel,packet,ticket)
        require(s.packet()==ext.packet() and r.snapshot()==role.snapshot(),'detached archival frame roundtrip')
        reads={r0:{'raw_sha':sha(role.read(external_scope,0,r0).unbound.numpy().tobytes()),'scores':list(role.read(external_scope,0,r0).scores),'trace_sha':sha(role.read(external_scope,0,r0).trace.numpy().tobytes()),'column_sha':sha(role.read(external_scope,0,r0).column.numpy().tobytes())}for r0 in lifecycle.ROLES}
        role_info[method]={'mode':mode,'ticket':dataclasses.asdict(ticket),'lexical_bytes':na,'role_bytes':nb,'map_payload_bytes':kernel.nbytes,'read_receipts':reads}
        attachments[method]['detached_archive_frame.bin']=packet
    require(role_info['canonical']['read_receipts']==role_info['compact']['read_receipts'],'detached native role component parity')
    require(digest(core)==summary['strict_owner_sha'],'attachment construction changed native owner')
    require(not any(isinstance(v,(Sidecar,lifecycle.RoleFrame))for v in vars(core).values()),'unexpected owner sidecar object; adapt boundary explicitly')
    # Production checkpoint export payload + synchronous torch.save, without
    # invoking path-mutating convenience setter on source owner.
    (payload,val),met=measure('native_export_checkpoint_payload',lambda:core.export_checkpoint_payload(use_fp16=False,reuse_tensors=True));metrics.append(met)
    require(data_sha256(payload['core_runtime_state'])==summary['strict_owner_sha'],'payload strict original owner digest')
    require(data_sha256(payload['language_memory_records'])==summary['records_sha'],'payload exact timestamped provenance')
    ck=out/'native_legacy.pt';_,met=measure('native_torch_save',lambda:torch.save(payload,str(ck)));metrics.append(met)
    require(digest(core)==summary['strict_owner_sha'],'saving changed native owner')
    checkpoint_sha=fsha(ck)
    print('native checkpoint',ck.stat().st_size,checkpoint_sha,'strict',summary['strict_owner_sha'],flush=True)
    for m,files in attachments.items():
        folder=out/('attachments_'+m);folder.mkdir();
        for n,b in files.items():(folder/n).write_bytes(b)
    metadata={'scope':'native checkpoint source identity and independent detached archive role example; no live source/fact authority','common_pin':COMMON,'native_source_sha':runtime_source_sha256(),
              'tokenizer_sha':core.tokenizer_sha256,'checkpoint_schema_version':payload['schema_version'],'native_file_size':ck.stat().st_size,'native_file_sha':checkpoint_sha,
              'native_owner':summary,'native_free_scores':scores,'native_training':{'physical_ticks':int(core.chemistry.tick)-tick,'pairs':12,'actual_sll_updates':train['spiking_token_updates']},
              'observed_source_evidence':source_meta,'detached_archive_role':{'scope':external_scope,'archive_sha':PINS['archive'],'row':idx,'archive_q_sha':d['q_sha'],'source_ids':d['ids'],'original_text':d['text'],'declared_fixture_frame':frame,'formats':role_info},
              'native_owner_mapping_boundary':'No Sidecar/RoleFrame objects owned by native Flat; external detached packet separately bound to actual source record/archive receipt, not stored as learned role/fact.'}
    (out/'owner_metadata.json').write_text(json.dumps(metadata,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
    (out/'capture_metrics.json').write_text(json.dumps(metrics,sort_keys=True,indent=2)+'\n')
    del payload,core

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();capture(a)
