"""Prospective bounded fixed-hybrid native hash geometry qualification.
Three matched arms, no selector, no learned hash design or HELD tuning. Source
page/gate weights refit on disjoint partitions of source FIT only. Each arm
trains from same exact persisted initial owner, then native A/B free probes.
"""
from __future__ import annotations
import argparse,json,inspect,random,lzma
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import asdict
from hashlib import sha256,sha1
import numpy as np
import torch
from .native_operator import base,Geometry,GenerationCase,TokenizedDialogPair,PROFILES,scoped,corpus_plan,summary_evaluation,weights_subset,K,WIDTH
from .native_operator_bank import OperatorKernel,KernelReader,DECLARED_WORK_CAP
from .engine import OperatorBank,KnowledgeFrame,Cost
from .tensor_sketch import TensorSketch
from .native_operator_checkpoint import persist_current_owner,file_pin
from .native_hash_alias_audit import side as hash_side,SPEC
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray,run_native_generation_probe

SEEDS=(14231,14233)
ARMS=('stock_hash','random_injective','balanced_stride_injective')
PLAN='hybrid'
STRIDES={'p01':((0,1),(7,5)),'p02':((11,3),(17,7)),'p12':((23,5),(29,9)),'abc':((31,7),(37,11))}


def stride_ids(n,width,offset,stride):
    req(width==64 and n<=width and stride%2==1,'fixed balanced stride design')
    # Evenly spaced distinct integer centers, then a fixed affine permutation.
    v=np.floor((np.arange(n)+.5)*width/n).astype(np.int64)
    return (offset+stride*v)%width

def fixed_kernel(geo,owner,arm):
    req(arm in ARMS,'predeclared fixed hash program arm')
    k=OperatorKernel(geo,owner+278)
    original=k.bank.sketches
    if arm!='stock_hash':
        sketches={}
        for name,(a,b,off)in SPEC.items():
            t=original[name]
            if arm=='random_injective':
                rng=np.random.default_rng(owner+278+off+911777);h1=rng.permutation(64)[:a];h2=rng.permutation(64)[:b]
            else:
                left,right=STRIDES[name];h1=stride_ids(a,64,*left);h2=stride_ids(b,64,*right)
            q=TensorSketch(h1,h2,t.left_sign,t.right_sign,64)
            req(q.nbytes==t.nbytes and len(set(h1))==len(h1) and len(set(h2))==len(h2),'equal immutable injective hash storage')
            req(np.array_equal(q.left_sign,t.left_sign)and np.array_equal(q.right_sign,t.right_sign),'same signed coefficients')
            sketches[name]=q
        bank=OperatorBank(k.bank.phases,sketches);frame=KnowledgeFrame(np.zeros(64))
        req(all(k.bank.compile(frame,p)==bank.compile(frame,p)==(64,True)for p in k.programs.values()),'fixed program topology/output')
        k.bank=bank
    req(sum(t.nbytes for t in k.bank.sketches.values())==1872,'common exact signed hash bytes')
    return k

def hash_proof(kernel):
    return {n:dict(left=hash_side(t.left_hash,t.left_sign,t.width),right=hash_side(t.right_hash,t.right_sign,t.width),bytes=t.nbytes,
       pair_sum_buckets=len(np.unique((t.left_hash[:,None]+t.right_hash[None,:])%t.width)))for n,t in kernel.bank.sketches.items()}

def source_partitions(rows,stage):
    eligible=[r for r in rows if r['split']=='fit'and(stage=='B'or r['stage']=='A')];weight=[];gate=[]
    for c in sorted({r['key'][2]for r in eligible}):
        rr=sorted([r for r in eligible if r['key'][2]==c],key=lambda r:r['key'])
        weight.extend(r for i,r in enumerate(rr)if i%3!=2);gate.extend(r for i,r in enumerate(rr)if i%3==2)
    req(bool(weight)and bool(gate)and not {r['key']for r in weight}&{r['key']for r in gate} and len(weight)+len(gate)==len(eligible),'FIT-only distinct weight/gate partition')
    return weight,gate

def source_reader(k,rows,fr,stage):
    w,g=source_partitions(rows,stage);f=lambda r:fr[tuple(r['key'])]
    reader=KernelReader.fit(k,PLAN,[f(r)for r in w],np.array([r['y']for r in w]),[f(r)for r in g],np.array([r['y']for r in g]))
    return reader,dict(weight_fit_keys=[r['key']for r in w],gate_fit_keys=[r['key']for r in g],weight_fit_n=len(w),gate_fit_n=len(g),scope='both disjoint source FIT subsets, no source CAL/HELD fit')

def unique_hashes(x):return len({np.ascontiguousarray(a).tobytes()for a in x})

def source_diagnostic(kernel,reader,rows,fr,stage):
    # Source CAL only, disjoint from both FIT partitions. Report all candidates;
    # no selection, fitting or threshold changes based on these outcomes.
    cal=sorted([r for r in rows if r['split']=='cal'and(stage=='B'or r['stage']=='A')],key=lambda r:r['key'])
    frames=[fr[tuple(r['key'])]for r in cal];Y=np.array([r['y']for r in cal]);H=np.stack([f.h for f in frames]);F=kernel.features(frames,PLAN)
    S=[];pagecounts=Counter();cost=Cost()
    for f in frames:
        v,idx,g,c=reader.read(f,1.,0.);S.append(v.sum(0));pagecounts.update(int(i)for i in idx);cost=cost+c
    S=np.asarray(S);margin=S[np.arange(len(S)),Y]-np.max(np.where(np.eye(3)[Y].astype(bool),-np.inf,S),axis=1)
    def fingerprint(x):
        # Cross-label exact feature collisions, descriptive only.
        keys=[np.ascontiguousarray(a).tobytes()for a in x];groups=defaultdict(Counter)
        for k,y in zip(keys,Y):groups[k][int(y)]+=1
        cross=sum(sum(v[a]*v[b]for a in range(3)for b in range(a+1,3))for v in groups.values())
        return dict(rank=int(np.linalg.matrix_rank(x)),distinct=unique_hashes(x),cross_label_exact_pairs=cross)
    return dict(n=len(cal),keys=[r['key']for r in cal],C=fingerprint(H),pages={str(i):fingerprint(F[:,i])for i in range(8)},
        source_correct=int((S.argmax(1)==Y).sum()),mean_margin=float(margin.mean()),median_margin=float(np.median(margin)),page_counts=dict(pagecounts),work=asdict(cost))

class FixedProvider:
    def __init__(self,reader):self.reader=reader;self.nbytes=reader.nbytes
    def read(self,frame,atp,ado,pos):
        pin=frame.digest;r,idx,g,c=self.reader.read(frame,atp,ado);req(frame.digest==pin and len(idx)==K,'immutable C/fixed-K physical route')
        return r,dict(pages=idx.tolist(),g=g.tolist(),plan=PLAN,operator_bytes=self.nbytes,operator_cost=asdict(c),plan_scope='fixed_hybrid_hash_geometry')
    def finish(self,scores,eventful):pass
    def observe(self,target,native_result=None):pass

def physical_distinguishability(logs,cases):
    # Actual native read receipts, no inferred score/correctness before forward.
    labels={c.prompt:c.accepted[0]for c in cases};items={}
    for r in logs:
        p=r.get('prompt');kind=r.get('kind')
        if p not in labels:continue
        q=items.setdefault(p,{'label':labels[p]})
        if kind=='ca3_observation' and 'raw' in r:q['raw_ca3_input']=r['raw']
        if kind=='ca3_prepared':q['ca3_query']=r['query'];q['ca3_poles']=tuple(r['poles']);q['ca3_pole_indices']=tuple(r['pole_indices'])
        if kind=='post_read'and r['pos']==0:
            q.update(C=r['frame'],raw_temporal=r['raw'],physical_presented=r['presented'],physical_transport=r['physical_transport'])
        if kind=='token_result'and r['pos']==0:q.update(score=r['score_hash'],eventful=r['eventful'])
    req(len(items)==len(cases)and all('C'in q and 'physical_transport'in q for q in items.values()),'actual native first source/transport receipt for every case')
    metrics={}
    for k in ('C','raw_ca3_input','ca3_query','ca3_poles','ca3_pole_indices','raw_temporal','physical_presented','physical_transport','score'):
        g=defaultdict(Counter)
        for v in items.values():
            if k in v:g[v[k]][v['label']]+=1
        cross=sum(sum(x*y for a,x in v.items()for b,y in v.items()if a<b)for v in g.values())
        metrics[k]=dict(distinct=len(g),cross_label_exact_pairs=cross,n=sum(sum(v.values())for v in g.values()))
    return dict(n=len(items),metrics=metrics,first_eventful=sum(x.get('eventful',False)for x in items.values()))

def work_summary(logs):
    rows=[r for r in logs if r.get('kind')=='post_read'];s=Counter();pages=Counter()
    for r in rows:s.update(r['operator_cost']);pages.update(r['pages'])
    return dict(reads=len(rows),work=dict(s),page_counts=dict(pages),max_counted=max((Cost(**r['operator_cost']).counted for r in rows),default=0))

def run(seed,assets,outpath,checkpoint):
    req(seed in SEEDS and not outpath.exists()and not checkpoint.exists(),'one fresh predeclared owner')
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB=corpus_plan(core,seed,compact=True)
    fr={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows};frames={base.prompt(r,k):fr[tuple(r['key'])]for r in rows for k in (0,1)}
    basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T;sham=np.linalg.qr(np.random.default_rng(seed+283).normal(size=(64,64)))[0]
    _,shape,modules=PROFILES['fullwindow_bank']
    import ziwago.organism.integrated as integ
    def blob(p):
        b=Path(p).read_bytes();return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    d=dict(seed=seed,status='preflight',arms={},scope='bounded fixed-hybrid hash geometry, same initial owner, FIT-only source fit/gate, native A3/B1',source=prov,words=list(words),
        native_a_train=[r['key']for r in a_train],native_b_train=[r['key']for r in b_train],a_cases=[asdict(c)for c in casesA],b_cases=[asdict(c)for c in casesB],
        shape=shape,width=WIDTH,k=K,full_vocab=50257,balanced_stride=STRIDES,hash_bytes=1872,declared_work_cap=DECLARED_WORK_CAP,
        runtime_blobs={'flat':blob(inspect.getfile(type(core))),'integrated':blob(integ.__file__)},runtime_versions={'torch':torch.__version__,'cuda_available':torch.cuda.is_available()},
        source_pins={x.name:file_pin(x)for x in Path(__file__).parent.glob('*.py')if x.name in ('native_hash_qualification.py','native_hash_alias_audit.py','native_operator_checkpoint.py','native_operator.py','native_operator_bank.py','engine.py','prepared.py','tensor_sketch.py','phasors.py','selector.py')})
    def save():
        t=outpath.with_suffix('.tmp');t.write_bytes(lzma.compress(json.dumps(d,allow_nan=False).encode(),preset=3));t.replace(outpath)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary');core.configure_online_learning(enabled=False)
        for r in a_train+b_train+a_held+b_held:
            for k in (0,1):
                ids=core.encode_text(base.prompt(r,k));y=core.encode_text(words[r['y']]);req(len(y)==2 and not set(y)&set(ids),'target IDs absent from prompt')
                for i in ids:core.get_vec64(i)
        d['initial_checkpoint']=persist_current_owner(core,checkpoint);pin=d['initial_checkpoint']['owner_pin'];d['initial_owner_pin']=pin
        d['initial_projector_pin']=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy());d['status']='running';save();print(seed,'exact initial owner checkpoint',d['initial_checkpoint']['file_bytes'],flush=True)
        def restore():
            req(file_pin(checkpoint)==d['initial_checkpoint']['file_sha256'],'exact initial checkpoint file')
            q=torch.load(checkpoint,map_location='cpu',weights_only=False);req(data_sha256(q)==pin,'exact initial checkpoint tree')
            core.load_runtime_state(q,remove_missing_attributes=True,_transactional=False);del q
            req(data_sha256(core.export_runtime_state())==pin,'exact initial owner restore')
        # Fixed arm order is known before outcomes; exact initial checkpoint
        # removes learning order carryover. Reverse on second owner.
        order=ARMS if seed==SEEDS[0]else ARMS[::-1];d['arm_order']=order
        common_layout={};common_part={}
        for arm in order:
            restore();kernel=fixed_kernel(geo,seed,arm);ar=dict(status='active',initial_owner_pin=pin,hash_proof=hash_proof(kernel),stages={});d['arms'][arm]=ar;save()
            for stage,train,cases,waves in [('A',a_train,casesA,3),('B',b_train,casesA+casesB,1)]:
                reader,part=source_reader(kernel,rows,fr,stage);layout=dict(reader_bytes=reader.nbytes,static_kernel_bytes=kernel.static_bytes,prepared_bytes=reader.prepared_bytes,prepared_nodes=reader.prepared.node_count)
                if stage in common_layout:req(layout==common_layout[stage]and part==common_part[stage],'equal installed topology/storage and source FIT budget')
                else:common_layout[stage]=layout;common_part[stage]=part
                provider=FixedProvider(reader);logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]};rec=dict(status='training',source_fit=part,layout=layout,source_CAL=source_diagnostic(kernel,reader,rows,fr,stage),train_ticks=0,weights=[],lesson_order=[]);ar['stages'][stage]=rec;save();tick=int(core.chemistry.tick)
                with scoped(core,provider,frames,basis,'post',logs,timing,sham):
                    for wave in range(waves):
                        rr=np.random.default_rng(seed+500+wave+(100 if stage=='B'else 0));schedule=[train[i]for _ in range(2)for i in rr.permutation(len(train))]
                        rec['lesson_order']+=[r['key']for r in schedule]
                        pairs=[TokenizedDialogPair('blue-native-hash-FIT',core.encode_text(base.prompt(r,0)),core.encode_text(words[r['y']]))for r in schedule]
                        w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+(4 if stage=='B'else 1),training_modules=modules)
                        rec['weights'].append(weights_subset(w));rec['train_ticks']=int(core.chemistry.tick)-tick;save();print(seed,arm,stage,'train',rec['train_ticks'],flush=True)
                    req(rec['train_ticks']==sum(timing['physical_ticks'])==(756 if stage=='A'else 168),'equal actual native training clock/dose')
                    learned=data_sha256(core.export_runtime_state());rec['learned_owner_pin']=learned;rec['train_transport']=list(logs);rec['train_work']=work_summary(logs)
                    nlog=len(logs);nr=len(timing['reader_ns']);np_=len(timing['physical_ns'])
                    post=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
                    req(data_sha256(core.export_runtime_state())==learned,'exact native held owner rollback')
                    req(post['physical_ticks']==sum(timing['physical_ticks'][np_:]),'exact held physical tick ledger')
                    rec['evaluation']=post;rec['metrics']=summary_evaluation(post,core,cases);rec['eval_transport']=logs[nlog:];rec['eval_work']=work_summary(logs[nlog:]);rec['actual_distinguishability']=physical_distinguishability(logs[nlog:],cases)
                    rec['eval_reader_us']=float(np.median(timing['reader_ns'][nr:])/1000.);rec['eval_physical_ns']=sum(timing['physical_ns'][np_:]);rec['eval_ticks']=post['physical_ticks']
                    rec['held_restore_exact']=True;rec['projector_pin']=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
                req(max(rec['train_work']['max_counted'],rec['eval_work']['max_counted'])<=DECLARED_WORK_CAP,'common declared operator work cap')
                rec['status']='complete';save();print(seed,arm,stage,'complete',rec['metrics']['total'],flush=True)
            aa={r['case_id']for r in ar['stages']['A']['evaluation']['rows']if r['completed_correct']};bb={r['case_id']for r in ar['stages']['B']['evaluation']['rows']if r['completed_correct']};ar['retention']=dict(retained=len(aa&bb),prior_correct=len(aa));ar['status']='complete';save()
        req(all(d['arms'][a]['stages'][s]['lesson_order']==d['arms'][ARMS[0]]['stages'][s]['lesson_order']for a in ARMS for s in ('A','B')),'identical actual lesson schedules')
        restore();d['restored_exact']=True;d['physical_ticks']=sum(r['train_ticks']+r['eval_ticks']for a in d['arms'].values()for r in a['stages'].values());d['status']='complete';save();print(seed,'COMPLETE',d['physical_ticks'],flush=True)
    except BaseException as e:
        d.update(status='refused',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True,choices=SEEDS);ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);a=ap.parse_args();run(a.seed,a.assets,a.out,a.checkpoint)
