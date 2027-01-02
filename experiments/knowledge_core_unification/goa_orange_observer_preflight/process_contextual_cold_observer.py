"""N63 controlled process-boundary source reissue, no native activation.

This is a research harness, not a network handler, durable source grant or
native checkpoint transport. Every child has its own local cold HKB owner and
independently derives the explicit request proof from a paid/raw recipe.
"""
from contextlib import contextmanager
from dataclasses import fields,is_dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
from types import SimpleNamespace
import json,os,resource,shutil,subprocess,sys
from pytest import MonkeyPatch
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange_integration.current_fpe_alignment import FPEAnchorPair
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ..goa_orange_integration.current_contrastive_set import calibrate_current_contrastive_set
from ..goa_orange_integration.batch_current_progressive_set import ProgressiveSetRequest
from ..goa_orange_integration.multi_calibrated_progressive_context import CalibratedProgressiveContext
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_contrastive_observer import actual
from .benchmark_structured_contextual_progressive_observer import issue,_PATHS
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,contextual_progressive_observer as co
from .observer import _receiver
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

_RECIPE='goa.n63.explicit-current-context-recipe.v1'
_ENVELOPE='goa.n63.paid-contextual-request.v1'
_MAX_RECIPE=16<<20
_MAX_WIRE=8<<20
_NATIVE_SEED=63011

def _require(test,msg):
    if not test:raise ValueError(msg)
def _sha(data):return sha256(data).hexdigest()
def _hex(s):
    _require(type(s)is str and 0<len(s)<=131072 and len(s)%2==0,'bounded exact recipe packet')
    v=bytes.fromhex(s);_require(v.hex()==s,'canonical recipe packet hex');return v

def _read_bounded(path,limit):
    p=Path(path);_require(0<p.stat().st_size<=limit,'bounded local process input file')
    raw=p.read_bytes();_require(0<len(raw)<=limit,'bounded local process input bytes');return raw

def _canonical_file(path,limit):
    raw=_read_bounded(path,limit);doc=decode(raw,limit);_require(encode(doc)==raw,'canonical explicit process input');return raw,doc

def _facet(r):return dict(anchor=r.anchor,identity=r.identity,packet=r.packet.hex())
def _pair(p):return dict(left=_facet(p.left),right=_facet(p.right),group=p.group)
def _plan(q):
    return dict(query=_facet(q.query),candidates=tuple(_facet(r)for r in q.candidates),query_group=q.query_group,
        budget_bits=q.budget_bits,policy=q.policy,round_width=q.round_width,max_depth=q.max_depth,stop_when_converged=q.stop_when_converged)

def make_bootstrap(seed=63021,engine='multi',split=True):
    """Controlled actual HKB fixture and explicit raw recipe; no serialized proof objects."""
    _require(engine in ('single','multi','multi_orientation')and type(seed)is int,'explicit fixture recipe')
    body,s,F,C,x,y,_=fixture(seed=seed,groups=20)
    plans=(ProgressiveSetRequest(x[0],y[:4],18,64),ProgressiveSetRequest(x[4],y[4:],19,32))
    modes=('raw_diagonal','cross_diagonal','cross_full')if engine=='multi_orientation'else('cross_diagonal',)*3
    ctx=[]
    for i,(mode,cal)in enumerate(zip(modes,('rank','gap','normalized_gap'),strict=True)):
        if engine=='single'and i:break
        residual=C[12:]if not split else C[12:28]if i==0 else C[28:]
        ctx.append(dict(key=mode if engine=='multi_orientation'else cal,mode=mode,regs=(.01,),maxiter=96,
            residual=tuple(_pair(z)for z in residual),calibration_mode=cal,risk=(1,3)if split else(1,10),
            requests=tuple(_plan(q)for q in plans)))
    recipe=dict(version=_RECIPE,namespace=body._owner.namespace,engine=engine,max_reads=4096,
        specs=tuple(dict(key=z.key,scope=z.scope,context=z.context,time=z.time,labels=z.labels,packets=tuple(p.hex()for p in z.packets))for z in s),
        fit=tuple(_pair(p)for p in F),select=tuple(_pair(p)for p in C[:12]),contexts=tuple(ctx))
    return body.dumps(),encode(recipe)

def reconstruct(body,recipe):
    _require(type(body)is KnowledgeBody and type(recipe)is dict and set(recipe)=={'version','namespace','engine','max_reads','specs','fit','select','contexts'}and recipe.get('version')==_RECIPE,
        'exact explicit process recipe schema')
    _require(recipe['namespace']==body._owner.namespace and recipe['engine']in ('single','multi','multi_orientation')and
        type(recipe['max_reads'])is int and 1<=recipe['max_reads']<=4096,'bounded explicit process recipe')
    def facet(v):
        _require(type(v)is dict and set(v)=={'anchor','identity','packet'},'exact explicit facet recipe')
        return FacetRequest(v['anchor'],v['identity'],_hex(v['packet']))
    def pairs(v,cap):
        _require(type(v)is list and 1<=len(v)<=cap,'bounded explicit paired recipe')
        out=[]
        for p in v:
            _require(type(p)is dict and set(p)=={'left','right','group'}and type(p['group'])is int,'exact paired recipe')
            out.append(FPEAnchorPair(facet(p['left']),facet(p['right']),p['group']))
        return tuple(out)
    _require(type(recipe['specs'])is list and len(recipe['specs'])==2,'exact typed source chart recipe')
    s=[]
    for v in recipe['specs']:
        _require(type(v)is dict and set(v)=={'key','scope','context','time','labels','packets'}and type(v['labels'])is list and type(v['packets'])is list and 1<=len(v['packets'])<=4096,'bounded source chart recipe')
        s.append(RegionSpec(v['key'],v['scope'],v['context'],v['time'],tuple(v['labels']),tuple(_hex(p)for p in v['packets'])))
    specs=tuple(s);fit=pairs(recipe['fit'],128);select=pairs(recipe['select'],128)
    _require(type(recipe['contexts'])is list and 1<=len(recipe['contexts'])<=8,'bounded current contexts recipe')
    contexts=[];models={}
    for c in recipe['contexts']:
        _require(type(c)is dict and set(c)=={'key','mode','regs','maxiter','residual','calibration_mode','risk','requests'}and
            type(c['requests'])is list and 1<=len(c['requests'])<=64 and type(c['regs'])is list and type(c['risk'])is list,'exact context recipe')
        key=(c['mode'],tuple(c['regs']),c['maxiter'])
        if key not in models:
            model=fit_current_contrastive(body,namespace=recipe['namespace'],specs=specs,fit=fit,select=select,
                mode=key[0],regs=key[1],maxiter=key[2],max_reads=recipe['max_reads']).proof
            _require(model is not None,'independent local model reconstruction refused')
            models[key]=model
        proof=calibrate_current_contrastive_set(body,orientation=models[key],residual=pairs(c['residual'],63),mode=c['calibration_mode'],
            risk=tuple(c['risk']),engine='union',max_reads=recipe['max_reads']).proof
        _require(proof is not None,'independent local calibration reconstruction refused')
        req=[]
        for v in c['requests']:
            _require(type(v)is dict and set(v)=={'query','candidates','query_group','budget_bits','policy','round_width','max_depth','stop_when_converged'}and
                type(v['candidates'])is list and 1<=len(v['candidates'])<=256,'bounded explicit plan recipe')
            req.append(ProgressiveSetRequest(query=facet(v['query']),candidates=tuple(facet(x)for x in v['candidates']),
                query_group=v['query_group'],budget_bits=v['budget_bits'],policy=v['policy'],round_width=v['round_width'],
                max_depth=v['max_depth'],stop_when_converged=v['stop_when_converged']))
        contexts.append(CalibratedProgressiveContext(c['key'],proof,tuple(req)))
    return dict(contexts=tuple(contexts),engine=recipe['engine'],max_reads=recipe['max_reads'])

def _resource():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return dict(process_peak_rss_bytes=int(r.ru_maxrss)*1024,process_cpu_ms=(r.ru_utime+r.ru_stime)*1000)

def _counts(reads,frames,fw):
    return dict(calls=len(reads),frame_wire_calls=len(frames),source_bytes=sum(len(pk)+len(fw(f))for _,pk,f in reads))

def _phase(reads,frames,fw,fn):
    reads.clear();frames.clear();start=perf_counter();cpu=process_time()
    out=fn();wall=(perf_counter()-start)*1000;cpums=(process_time()-cpu)*1000
    return out,dict(wall_ms=wall,cpu_ms=cpums,**_counts(reads,frames,fw),**_resource())

def _plain(v):
    if is_dataclass(v):return {f.name:_plain(getattr(v,f.name))for f in fields(v)}
    if type(v)is bytes:return {'bytes_hex':v.hex()}
    if type(v)is dict:return {k:_plain(x)for k,x in v.items()}
    if type(v)in (tuple,list):return [_plain(x)for x in v]
    return v

def _request(args,path,wire):
    if path=='full':return u.ContextualProgressiveObserverRequest(**args,wire=wire)
    return u.CompactContextualProgressiveObserverRequest(**args,wire=wire,verification_mode=path)

def _setup(directory,reads,frames,fw):
    d=Path(directory);raw=_read_bounded(d/'source.json',_MAX_RECIPE);recipe_raw,recipe=_canonical_file(d/'recipe.json',_MAX_RECIPE)
    # This process owns its restored HKB. No prior proof object, pickle,
    # producer memory or native carrier is loaded.
    (body,args),stats=_phase(reads,frames,fw,lambda:_restore_and_reconstruct(raw,recipe))
    _require(body.dumps()==raw,'cold HKB restore not exact')
    return raw,recipe_raw,body,args,stats

def _restore_and_reconstruct(raw,recipe):
    body=KnowledgeBody.loads(raw)
    return body,reconstruct(body,recipe)

def producer(directory,path):
    _require(path in _PATHS,'explicit producer kind')
    d=Path(directory)
    with MonkeyPatch.context()as mp:
        reads,frames,fw=instrument(mp);raw,recipe_raw,body,args,setup_stats=_setup(d,reads,frames,fw)
        (v,r),emit=_phase(reads,frames,fw,lambda:issue(body,args,path))
        start=process_time();commit=u.commit_typed_observer_request(r);commit_cpu=(process_time()-start)*1000
        meta=dict(version=_ENVELOPE,path=path,engine=args['engine'],max_reads=args['max_reads'],wire_bytes=len(v.wire),
            wire_sha=_sha(v.wire),recipe_sha=_sha(recipe_raw),baseline_archive_sha=_sha(raw),commitment=commit.digest)
        header=encode(meta);(d/'wire.bin').write_bytes(v.wire);(d/'request.json').write_bytes(header)
        _require(body.dumps()==raw,'producer mutated HKB')
        return dict(pid=os.getpid(),path=path,cold_restore=True,archive_bytes=len(raw),recipe_bytes=len(recipe_raw),
            setup=setup_stats,emit=emit,commit_cpu_ms=commit_cpu,wire_bytes=len(v.wire),header_bytes=len(header),
            wire_sha=meta['wire_sha'],full_wire_sha=meta['wire_sha']if path=='full'else v.full_wire_sha,
            paid_shared_table_bytes=0 if path=='full'else v.shared_table_bytes,**_resource())

def _alter(body,raw,variant):
    if variant=='current':return body
    if variant=='foreign':return KnowledgeBody.loads(encode(dict(decode(raw,_MAX_RECIPE),namespace='foreign-n63')))
    actions=decode(raw,_MAX_RECIPE)['actions']
    if variant=='stale':
        obs=next(o for op,o in actions if op=='write'and o['source']=='y:a9:0:0')
        body.write(encode(dict(obs,revision=1)),expected_prior=0)
    elif variant=='revoked':
        for name in ('y:yheld0:0:0','y:yheld0:0:1'):
            obs=next(o for op,o in actions if op=='write'and o['source']==name)
            body.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    else:raise ValueError('explicit local source variant')
    return body

def _observe_once(body,request,commit,a,reads,frames,fw,variant):
    before=None if variant!='current'else _receiver(a)[1]
    result,stats=_phase(reads,frames,fw,lambda:u.inspect_typed_current_observer(body,request=request,commitment=commit,receiver=a))
    neutral(result)
    _require(result.external_source_calls==stats['calls']==stats['frame_wire_calls']and result.external_source_bytes==stats['source_bytes'],
        'actual receiver source accounting differs')
    if variant=='current':
        _require(result.canonical_reissue_matched and result.native==before==_receiver(a)[1]and result.native is not None,'exact stock/current process observation mismatch')
    else:
        _require(not result.canonical_reissue_matched and result.native is None,'stale/revoked/foreign process observation admitted')
        if variant=='foreign':_require(stats['calls']==0,'foreign source read unexpectedly')
    return dict(status=result.status,matched=result.canonical_reissue_matched,external_status=result.external_status,
        external_sha=result.advisory_sha,scientific_sha=None if not result.canonical_reissue_matched else _sha(encode(_plain(result.inspection.contexts))),
        native=None if result.native is None else _plain(result.native),actual_native_admission=result.actual_native_admission,
        source_authenticated=result.source_authenticated,source_association_verified=result.source_association_verified,
        physical_ticks_added=result.physical_ticks_added,stats=stats)

def receiver(directory,path,variant='current'):
    _require(path in _PATHS and variant in ('current','stale','revoked','foreign'),'explicit receiver kind and source variant')
    d=Path(directory);wire=_read_bounded(d/'wire.bin',_MAX_WIRE);header,meta=_canonical_file(d/'request.json',4096)
    _require(type(meta)is dict and set(meta)=={'version','path','engine','max_reads','wire_bytes','wire_sha','recipe_sha','baseline_archive_sha','commitment'}and
        meta['version']==_ENVELOPE and meta['path']==path and type(meta['wire_bytes'])is int and 1<=len(wire)<=_MAX_WIRE and
        meta['wire_bytes']==len(wire)and meta['wire_sha']==_sha(wire),'explicit paid request transport mismatch')
    with MonkeyPatch.context()as mp:
        reads,frames,fw=instrument(mp);raw,recipe_raw,body,args,setup_stats=_setup(d,reads,frames,fw)
        _require(meta['recipe_sha']==_sha(recipe_raw)and meta['baseline_archive_sha']==_sha(raw)and meta['engine']==args['engine']and meta['max_reads']==args['max_reads'],
            'explicit local recipe/bootstrap mismatch')
        # This is an independently reconstructed prior explicit request proof;
        # the actual live owner may since have changed. No source authorization.
        request=_request(args,path,wire);commit=u.TypedObserverRequestCommitment(meta['commitment'])
        _require(u.commit_typed_observer_request(request)==commit,'explicit independently reconstructed request commitment mismatch')
        actual_restore=None;actual_restore_mode='cold_baseline_archive';negative_archive_bytes=0
        if variant!='current':
            # No in-process mutation fallback in the final harness. The actual
            # changed local source is a separately provisioned on-disk archive.
            actual_path=d/'current_source.json'
            _require(actual_path.is_file(),'missing already-changed cold source archive')
            actual_raw=_read_bounded(actual_path,_MAX_RECIPE);negative_archive_bytes=len(actual_raw)
            prior_owner=body._owner
            body,actual_restore=_phase(reads,frames,fw,lambda:KnowledgeBody.loads(actual_raw))
            _require(body._owner is not prior_owner and body.dumps()==actual_raw and actual_raw!=raw,'independent already-changed cold source restore mismatch')
            actual_restore_mode='cold_changed_archive'
        current_bytes=body.dumps()
        def forbidden(*a,**kw):raise AssertionError('attempted native delivery, learning or stale metadata')
        mp.setattr(port,'local_afferent',forbidden);mp.setattr(port.Session,'learn_observed',forbidden)
        if variant!='current':mp.setattr(co,'_receiver',forbidden)
        observations={};receiver_setup={};fresh_current_refusal=None
        if variant=='current':
            start=perf_counter();cpu=process_time()
            with actual(_NATIVE_SEED)as(q,a,h,other,weight_sha):
                receiver_setup['fresh_lane1']=dict(wall_ms=(perf_counter()-start)*1000,cpu_ms=(process_time()-cpu)*1000)
                stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
                with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False)as published:
                    observations['fresh_lane1_source_only']=_observe_once(body,request,commit,a,reads,frames,fw,variant)
                    assert not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[] and stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages
        # The acquired-role fixture is component material, not native
        # learned content or physical source response. Issuer is local.
        start=perf_counter();cpu=process_time()
        a,refs=native_fixture();lease=a.view.compose(*refs)
        import torch
        a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
        receiver_setup['acquired_component']=dict(wall_ms=(perf_counter()-start)*1000,cpu_ms=(process_time()-cpu)*1000)
        with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
            with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
                with mp.context()as scoped:
                    scoped.setattr(a.bank,'plan',forbidden)
                    observations['acquired_role_component']=_observe_once(body,request,commit,a,reads,frames,fw,variant)
                    if variant=='revoked':
                        # Even a new exact current diagnostic after revocation
                        # must not turn a missing relation into stock metadata.
                        (v2,r2),emit2=_phase(reads,frames,fw,lambda:issue(body,args,path))
                        commit2=u.commit_typed_observer_request(r2)
                        y,read2=_phase(reads,frames,fw,lambda:u.inspect_typed_current_observer(body,request=r2,commitment=commit2,receiver=a))
                        neutral(y)
                        _require(y.canonical_reissue_matched and y.native is None and y.status=='contextual_scope_not_all_complete' and
                            y.external_source_calls==read2['calls']==read2['frame_wire_calls'],'fresh revoked source diagnostic admitted or mismatched')
                        fresh_current_refusal=dict(status=y.status,matched=y.canonical_reissue_matched,wire_bytes=len(v2.wire),emit=emit2,receive=read2)
                assert not w.delivered and not w.frame_rows and not w.local_rows
            assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
        assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank and body.dumps()==current_bytes
        if variant=='current':
            x=observations['acquired_role_component']['native'];assert len(x['role_records'])==3 and x['zap']['deferred_roles']==['relation']
            assert observations['fresh_lane1_source_only']['scientific_sha']==observations['acquired_role_component']['scientific_sha']
        return dict(pid=os.getpid(),path=path,variant=variant,cold_restore=True,archive_bytes=len(raw),recipe_bytes=len(recipe_raw),
            setup=setup_stats,actual_restore=actual_restore,actual_source_restore_mode=actual_restore_mode,
            additional_negative_archive_bytes=negative_archive_bytes,receiver_setup=receiver_setup,wire_bytes=len(wire),header_bytes=len(header),wire_sha=meta['wire_sha'],
            baseline_archive_sha=_sha(raw),actual_archive_sha=_sha(current_bytes),observations=observations,fresh_current_refusal=fresh_current_refusal,**_resource())

def _run_child(root,kind,path,variant='current'):
    cmd=[sys.executable,'-m',__name__,kind,str(root),path]
    if kind=='receiver':cmd.append(variant)
    env=dict(os.environ);env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='0')
    start=perf_counter()
    res=subprocess.run(cmd,cwd=Path.cwd(),env=env,capture_output=True,text=True,timeout=240)
    if res.returncode:
        raise RuntimeError(f'{kind} {path} {variant} process failed: {res.stderr[-4000:]} {res.stdout[-2000:]}')
    out=json.loads(res.stdout.strip().splitlines()[-1]);out['subprocess_elapsed_ms']=(perf_counter()-start)*1000
    return out

def _bootstrap_child(root,raw,recipe):
    root.mkdir(parents=True,exist_ok=False)
    (root/'source.json').write_bytes(raw);(root/'recipe.json').write_bytes(recipe)

def _transfer(src,dst):
    # Actual separate-file transfer only of paid external wire and commitment
    # envelope, never a proof pickle/cache, source owner or native carrier.
    for name in ('wire.bin','request.json'):shutil.copyfile(src/name,dst/name)
    return sum((dst/name).stat().st_size for name in ('wire.bin','request.json'))

def run_case(root,raw,recipe,path,variants=('current',)):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);pd=root/'producer';_bootstrap_child(pd,raw,recipe)
    p=_run_child(pd,'producer',path);receivers=[]
    for variant in variants:
        rd=root/('receiver-'+variant);_bootstrap_child(rd,raw,recipe);paid=_transfer(pd,rd)
        if variant!='current':
            # Independently prepared cold current replica, not a producer
            # proof cache. Receiver will restore this actual changed owner
            # after rebuilding the prior explicit request from reference.
            changed=_alter(KnowledgeBody.loads(raw),raw,variant).dumps()
            _require(changed!=raw,'negative cold archive did not change')
            (rd/'current_source.json').write_bytes(changed)
        r=_run_child(rd,'receiver',path,variant)
        if variant!='current':assert r['actual_source_restore_mode']=='cold_changed_archive'and r['additional_negative_archive_bytes']==len(changed)
        assert r['pid']!=p['pid'] and r['wire_sha']==p['wire_sha'] and paid==r['wire_bytes']+r['header_bytes']
        receivers.append(r)
    wire=(pd/'wire.bin').read_bytes()
    import gzip
    gz=gzip.compress(wire,compresslevel=6,mtime=0);assert gzip.decompress(gz)==wire
    return dict(producer=p,receivers=receivers,paid_request_bytes=p['wire_bytes']+p['header_bytes'],
        one_off_cold_bootstrap_bytes=p['archive_bytes']+p['recipe_bytes'],
        gzip6_wire_bytes=len(gz),gzip_accepted_observer_format=False)

if __name__=='__main__':
    # __name__ is '__main__' here; subprocess module name is explicitly
    # used by the coordinator import, not derived from untrusted wire.
    kind,directory,path,*rest=sys.argv[1:]
    _require(kind in ('producer','receiver'),'explicit process role')
    result=producer(directory,path)if kind=='producer'else receiver(directory,path,rest[0]if rest else'current')
    print(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False))
