"""Independent exact rollback performance experiments. Disposable only.
Test CPU uncompressed private generation snapshots and GPU batched exact byte
comparison at restore preflight, preserving existing evaluation guards and
validation. No source modifications in production; no hidden state skip.
"""
import argparse,collections,contextlib,cProfile,hashlib,inspect,io,json,pstats,random,time,weakref,textwrap
from pathlib import Path
import numpy as np
import psutil
import torch
import ziwago.cortex.moe_cortex as mc
import ziwago.organism.flat as fm
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256

class BatchExactEqual:
    """One single-owner restore preflight, exact GPU byte comparisons, no tolerance.
    Only eligible independently-owned contiguous tensor pairs. Revalidate exact
    object identities, both versions, storage/layout before use. Fallback to
    native equality for aliasing, packed, host, noncontiguous, unknown or changed
    pairs. The ordinary overlap-safe preflight still executes unchanged.
    """
    def __init__(self):self.cache={};self.stats=collections.Counter();self.orig_prepare=mc._prepare_overlap_safe_sources;self.orig_equal=mc._runtime_tensor_bytes_equal
    @staticmethod
    def sig(t):return (int(t._version),tuple(t.shape),t.dtype,t.device,tuple(t.stride()),t.storage_offset(),t.untyped_storage().data_ptr())
    def prepare(self,current,state,memo):
        self.orig_prepare(current,state,memo);self.cache.clear();self.stats['preflights']+=1
        storages=collections.defaultdict(set)
        for t in mc._iter_runtime_tensors(current):
            k=mc._storage_key(t)
            if k is not None:storages[k].add(id(t))
        pairs={}
        def visit(cur,saved):
            if isinstance(saved,torch.Tensor):
                if (isinstance(cur,torch.Tensor) and cur is not saved and cur.device.type=='cuda' and cur.device==saved.device and cur.dtype==saved.dtype and cur.shape==saved.shape and cur.numel()>0 and cur.is_contiguous() and saved.is_contiguous() and not cur.is_neg() and not saved.is_neg() and not cur.is_conj() and not saved.is_conj()):
                    # No other live target shares this backing storage, and
                    # the saved source is completely independent of all live
                    # target storages. Future native copies cannot invalidate
                    # a cached byte result through a distinct live view.
                    ckey=mc._storage_key(cur);skey=mc._storage_key(saved)
                    if len(storages.get(ckey,()))==1 and skey not in storages:
                        pairs[(id(cur),id(saved))]=(cur,saved)
                return
            if isinstance(saved,dict):
                if '__object_ref__' in saved or '__path__' in saved or '__slice__' in saved:return
                if '__object__' in saved:
                    ca=vars(cur) if hasattr(cur,'__dict__') else {}
                    for n,t in saved.get('attributes',{}).items():visit(ca.get(n),t)
                    return
                if '__sequence__' in saved:
                    cs=list(cur) if isinstance(cur,(list,tuple,set)) else []
                    for i,t in enumerate(saved.get('items',[])):visit(cs[i] if i<len(cs) else None,t)
                    return
                if '__deque__' in saved:
                    from collections import deque
                    cs=list(cur) if isinstance(cur,deque) else []
                    for i,t in enumerate(saved['__deque__']):visit(cs[i] if i<len(cs) else None,t)
                    return
                ca=cur if isinstance(cur,dict) else vars(cur) if hasattr(cur,'__dict__') else {}
                for n,t in saved.items():visit(ca.get(n),t)
            elif isinstance(saved,list):
                cs=cur if isinstance(cur,(tuple,list)) else []
                for i,t in enumerate(saved):visit(cs[i] if i<len(cs) else None,t)
        visit(current,state);by_device=collections.defaultdict(list)
        for k,(a,b) in pairs.items():by_device[a.device].append((k,a,b))
        with torch.no_grad():
            for group in by_device.values():
                for start in range(0,len(group),128):
                    block=group[start:start+128];bits=[(a.reshape(-1).view(torch.uint8)==b.reshape(-1).view(torch.uint8)).all() for _,a,b in block]
                    flags=torch.stack(bits).cpu().tolist();self.stats['packed_host_reads']+=1;self.stats['precompared_pairs']+=len(block)
                    for (k,a,b),flag in zip(block,flags):self.cache[k]=(weakref.ref(a),weakref.ref(b),self.sig(a),self.sig(b),bool(flag))
        return None
    def equal(self,a,b):
        if a is b:return True
        k=(id(a),id(b));r=self.cache.get(k)
        if r is not None and r[0]() is a and r[1]() is b and r[2]==self.sig(a) and r[3]==self.sig(b):self.stats['hits']+=1;return r[4]
        if a.device.type=='cuda' and a is not b:self.stats['fallback_cuda']+=1
        return self.orig_equal(a,b)

@contextlib.contextmanager
def experiment(mode):
    old_paths=mc.export_runtime_paths;old_mc=mc._prepare_overlap_safe_sources;old_fm=fm._prepare_overlap_safe_sources;old_equal=mc._runtime_tensor_bytes_equal;old_fm_eq=fm._runtime_tensor_bytes_equal
    batch=None;cls=fm.ZiwagoPureSynapticDialogueOrganismV14;old_context=cls.evaluation_context
    try:
        if mode in ('unpacked_cpu','lazy_unpacked_cpu'):
            def paths(root,paths,*,pack_synapses=False):return old_paths(root,paths,pack_synapses=False)
            mc.export_runtime_paths=paths
        elif mode=='batch_cuda':
            batch=BatchExactEqual();mc._prepare_overlap_safe_sources=batch.prepare;fm._prepare_overlap_safe_sources=batch.prepare;mc._runtime_tensor_bytes_equal=batch.equal;fm._runtime_tensor_bytes_equal=batch.equal
        if mode in ('lazy_paths','lazy_scalar','lazy_unpacked_cpu'):
            fn=inspect.unwrap(old_context);source=textwrap.dedent(inspect.getsource(fn))
            eager='    locate_versioned_tensors(snapshot)\n'; target='            if changed_before_restore:\n                restore_errors = []'
            assert source.count(eager)==1 and source.count(target)==1
            source=source.replace(eager,'').replace(target,'            if changed_before_restore:\n                locate_versioned_tensors(snapshot)\n                restore_errors = []')
            if mode in ('lazy_scalar','lazy_unpacked_cpu'):
                needle='    def disable(obj):\n        if id(obj) in visited:';assert source.count(needle)==1
                source=source.replace(needle,'    def disable(obj):\n        if type(obj) in (str,int,float,bool,bytes,type(None)) or isinstance(obj,torch.Tensor):\n            return\n        if id(obj) in visited:')
            # Keep the original module globals live: test fault injection and
            # dynamic dependency overrides must still reach the native guard.
            # A copied globals dict would hide monkeypatches of repair helpers.
            name='_ask_eval_lazy_context';assert source.count('def evaluation_context(')==1
            source=source.replace('def evaluation_context(',f'def {name}(',1)
            g=fn.__globals__;assert name not in g
            try:
                exec(compile(source,'<disposable lazy evaluation diagnostics>','exec'),g);cls.evaluation_context=g[name]
            finally:g.pop(name,None)
        yield batch
    finally:
        cls.evaluation_context=old_context
        mc.export_runtime_paths=old_paths;mc._prepare_overlap_safe_sources=old_mc;fm._prepare_overlap_safe_sources=old_fm;mc._runtime_tensor_bytes_equal=old_equal;fm._runtime_tensor_bytes_equal=old_fm_eq

def gpu_unit_checks(batch):
    if not torch.cuda.is_available():return None
    def pair(values):return torch.tensor(values,dtype=torch.int32,device='cuda').view(torch.float32)
    a=pair([0,-2147483648,2143289345]);b=a.clone();c=pair([0,0,2143289346]);cur={'a':a,'c':c};saved={'a':b,'c':a.clone()};m={};batch.prepare(cur,saved,m)
    assert batch.equal(a,b) and not batch.equal(c,saved['c']);b.view(torch.int32)[0]=1;assert not batch.equal(a,b),'version change must fall back'
    # Shared-target views are excluded, then delegated to native overlap guard.
    t=torch.arange(16,device='cuda',dtype=torch.float32);x=t[:8];y=t[4:12];sx=x.clone();sy=y.clone();m={};batch.prepare({'x':x,'y':y},{'x':sx,'y':sy},m);assert (id(x),id(sx)) not in batch.cache and (id(y),id(sy)) not in batch.cache
    # Compare exact source and current bytes after a safe source swap via native loader.
    u=torch.tensor([1.,2.],device='cuda');v=torch.tensor([3.,4.],device='cuda');owner={'u':u,'v':v};state={'u':v,'v':u};r=mc.load_runtime_tree(owner,state,_reuse_current_tensors=True);assert r['u'].cpu().tolist()==[3.,4.] and r['v'].cpu().tolist()==[1.,2.]
    return {'signed_zero_nan_payload':True,'version_fallback':True,'overlap_restore':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);p.add_argument('--n',type=int,default=4);p.add_argument('--profile',action='store_true');p.add_argument('--modes',nargs='+',default=None);a=p.parse_args()
    torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def sync():
        if a.device=='cuda':torch.cuda.synchronize()
    def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
    def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device)
    loop=c.spiking_language_loop;labels=[c.encode_text('red')[0],c.encode_text('blue')[0],c.eos_token_id];loop.ensure_tokens(labels);c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    prompts=['What color is the lantern?','What color is the cup?','The stone is red. Which color is the stone?','The leaf is blue. Name the color of the leaf.'][:a.n]
    for q in prompts:c.encode_text(q)
    anchor=digest(c);w_sha=data_sha256(loop.w_projector);proc=psutil.Process();modes=a.modes or (['stock','unpacked_cpu'] if a.device=='cpu' else ['stock','batch_cuda']);emit({'stage':'start','source_sha':'cad6c5d7aba3f75a7682516649ec79fb3de0924f','device':a.device,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'modes':modes,'prompts':prompts,'anchor_sha':anchor,'W_sha':w_sha,'rss_mib':proc.memory_info().rss/2**20})
    results={}
    for mode in modes:
        rows=[];timers=collections.defaultdict(list)
        with experiment(mode) as opt:
            if opt:emit({'stage':'gpu_unit_checks','results':gpu_unit_checks(opt)})
            with ExternalEvaluationBackupCache() as cache:
                for i,q in enumerate(prompts):
                    if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
                    sync();t=time.perf_counter()
                    with c.evaluation_context(external_backup_cache=cache):
                        sync();entered=time.perf_counter();tick0=int(c.chemistry.tick)
                        r=c.pure_neural_generate_response(q,max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0)
                        sync();decoded=time.perf_counter();tick=int(c.chemistry.tick)-tick0
                        trace=[{'pos':z.get('position'),'event':z.get('mesh_event_available'),'selected':z.get('decision',{}).get('selected_token_id'),'committed':z.get('decision',{}).get('committed')} for z in c.last_token_evidence_trace]
                        row={'index':i,'response':r['pure_weight_generated_response'],'finish':r['generation_finish_reason'],'trace':trace,'ticks':tick}
                    sync();restored=time.perf_counter();d=digest(c);end=time.perf_counter();assert d==anchor,('runtime digest mismatch',mode,i,anchor,d);assert data_sha256(loop.w_projector)==w_sha
                    row.update(enter_s=entered-t,decode_s=decoded-entered,exit_s=restored-decoded,eval_s=restored-t,digest_s=end-restored,exact_restore=True,rss_mib=proc.memory_info().rss/2**20,gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None);rows.append(row);emit({'stage':'row','mode':mode,**row})
                emit({'stage':'mode','mode':mode,'rows':rows,'cache_hits':cache.hits,'cache_misses':cache.misses,'cache_bytes_written':cache.bytes_written,'stats':dict(opt.stats) if opt else None,'warm_median_eval_s':float(np.median([r['eval_s'] for r in rows[1:]] or [rows[0]['eval_s']]))})
        results[mode]=rows
    base=results['stock'];cmp={}
    for mode,rows in results.items():
        cmp[mode]={'identical_native_trace_output_and_ticks':sum(all(x[k]==y[k] for k in ('response','finish','trace','ticks')) for x,y in zip(base,rows)),'n':len(rows),'warm_eval_s':float(np.median([r['eval_s'] for r in rows[1:]] or [rows[0]['eval_s']])),'warm_enter_s':float(np.median([r['enter_s'] for r in rows[1:]] or [rows[0]['enter_s']])),'warm_decode_s':float(np.median([r['decode_s'] for r in rows[1:]] or [rows[0]['decode_s']])),'warm_exit_s':float(np.median([r['exit_s'] for r in rows[1:]] or [rows[0]['exit_s']])),'max_gpu_peak_mib':max([r['gpu_peak_mib'] for r in rows if r['gpu_peak_mib'] is not None],default=None),'max_rss_mib':max(r['rss_mib'] for r in rows)}
    emit({'stage':'summary','comparison':cmp,'scope':'fresh stock native untrained 3-output prompt windows; exact owner runtime digest after each eval, no native learning or full-language claim'})
    if a.profile:
        pro=cProfile.Profile()
        with ExternalEvaluationBackupCache() as cache:
            with c.evaluation_context(external_backup_cache=cache):c.pure_neural_generate_response(prompts[0],max_tokens=3)
            pro.enable()
            with c.evaluation_context(external_backup_cache=cache):c.pure_neural_generate_response(prompts[-1],max_tokens=3)
            sync();pro.disable()
        assert digest(c)==anchor
        io_=io.StringIO();pstats.Stats(pro,stream=io_).strip_dirs().sort_stats('cumulative').print_stats(30);emit({'stage':'profile','note':'one extra stock eval, cProfile inclusive nested results; not baseline timing','profile':io_.getvalue()})
    c.close()
if __name__=='__main__':main()
