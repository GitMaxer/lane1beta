#!/usr/bin/env python3
"""Prospective actual V38 read-only evaluation after ordinary A->B; no W writes by candidate."""
from pathlib import Path
import sys,contextlib,functools,argparse,gzip,json,base64,hashlib,random,resource,time,ast
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; E=HERE.parent; ROOT=E.parents[2]
sys.path[:0]=[str(E),str(E/'v38_address_read_transport'),str(ROOT)]
import run_stock_retention_v17f as h
from run_native_factorial_v17a import selected_reader
from read_transport import Transport,AddressLedger
SEEDS=(4213,)
ARMS=('stock','ledger_mean','ledger_block_sham')
def require(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(r,n):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy()
    require(a.shape==(n,) and sha(b)==r.get('sha256',r.get('raw_sha')) and np.isfinite(a).all(),'exact native tensor');return a

def first_record(core,nr,z):
    rank=z['ranks'][0];require(rank['eventful'] and rank['target'] is None and rank['prefix']==[],'actual target-free first event')
    q=next(r for r in z['source_receipts'] if r['stage']=='v17_source_selected')
    a=raw(q['postcleanup'],64);read=selected_reader(core,nr,dict(z,ranks=[rank]))[0][0]
    return dict(q=a,r=read,row=q['selected_row'],dyad=tuple(sorted(ast.literal_eval(q['source_key'])[0])),form=int(z['source_id'].rsplit('-',1)[1]),source=z['source_id'])

def make_models(core,nr,old,new):
    a={k:first_record(core,nr,z) for k,z in old.items()};b={k:first_record(core,nr,z) for k,z in new.items()}
    require(set(a)==set(b) and all(a[k]['row']==b[k]['row'] and np.array_equal(a[k]['q'],b[k]['q']) for k in a),'old source physical q/row must remain identical')
    require(all(v['row'] is not None for v in a.values()),'prior actual row authority')
    ledger=AddressLedger.capture('native-eval-epoch',[v['row'] for v in a.values()],np.stack([v['q'] for v in a.values()]))
    dyads=sorted({v['dyad'] for v in a.values()});require(len(dyads)==2,'two participant dyads')
    models={};details={}
    for held in dyads:
        f=[k for k,v in a.items() if v['dyad']!=held and v['form']==0];c=[k for k,v in a.items() if v['dyad']!=held and v['form']==1]
        require(len(f)==len(c)==4,'frozen fit/CAL opposite dyad')
        def arr(d,ks,name):return np.stack([d[k][name] for k in ks])
        d=arr(a,f,'r').astype('float64')-arr(b,f,'r');cap=float(np.median(np.linalg.norm(d,axis=1)));mean=d.mean(axis=0);mean*=min(1,cap/max(np.linalg.norm(mean),1e-12))
        cal=arr(a,c,'r').astype('float64')-arr(b,c,'r');base=np.linalg.norm(cal,axis=1);alpha=0.
        for strength in (.25,.5,.75,1.):
            if np.all(np.linalg.norm(cal-strength*mean,axis=1)<base-1e-12):alpha=strength
        mean*=alpha
        models[held]=(alpha,mean);details[str(held)]=dict(fit=[a[k]['source']for k in f],cal=[a[k]['source']for k in c],alpha=alpha,cap=cap,fit_held_address_overlap=len({(a[k]['row'],sha(a[k]['q'].tobytes()))for k in f}&{(a[k]['row'],sha(a[k]['q'].tobytes()))for k in a if a[k]['dyad']==held}),cal_held_address_overlap=len({(a[k]['row'],sha(a[k]['q'].tobytes()))for k in c}&{(a[k]['row'],sha(a[k]['q'].tobytes()))for k in a if a[k]['dyad']==held}))
    return ledger,models,a,details

def endpoint_factorial(core,nr,old,post,WA,WB,models,meta,emit):
    """Detached actual matrices, no reconstructed W, no counterfactual rollout."""
    require(WA.shape==WB.shape==(516,50257) and WA.dtype==WB.dtype==torch.float32,'actual complete W endpoint matrices')
    def recorded(z):
        x=base64.b64decode(z['ranks'][0]['score_f32_b64'],validate=True);require(sha(x)==z['ranks'][0]['score_f32_sha256'],'recorded full score bytes');return torch.from_numpy(np.frombuffer(x,dtype='<f4').copy())
    def metrics(v,target):
        other=v.clone();other[target]=-torch.inf
        return dict(winner=int(v.argmax()),target_rank=1+int((v>v[target]).sum()),target_minus_eos=float(v[target]-v[50256]),target_margin=float(v[target]-other.max()))
    items=[]
    for k in old:
        a=first_record(core,nr,old[k]);b=first_record(core,nr,post[k]);x=torch.from_numpy(a['r']);y=torch.from_numpy(b['r']);alpha,mean=models[meta[k]['dyad']];target=old[k]['expected'][0]
        scores={'AA':x@WA,'BB':y@WB,'AB':x@WB,'BA':y@WA,'mean_BB':(y+torch.from_numpy(mean.astype('<f4')))@WB}
        ea=float((scores['AA']-recorded(old[k])).abs().max());eb=float((scores['BB']-recorded(post[k])).abs().max());require(torch.allclose(scores['AA'],recorded(old[k]),atol=2e-6,rtol=2e-6) and torch.allclose(scores['BB'],recorded(post[k]),atol=2e-6,rtol=2e-6),'actual endpoints must reproduce actual native scores')
        items.append(dict(source=old[k]['source_id'],prior_exact=old[k]['exact'],target=target,endpoint_errors=[ea,eb],alpha=alpha,metrics={n:metrics(v,target) for n,v in scores.items()}))
    emit(dict(stage='v39b_endpoint_factorial',rows=items,W_A_sha=h.h(WA),W_B_sha=h.h(WB),scope='detached actual matrices and archived reads, no native rollout or write'))

@contextlib.contextmanager
def intervention(core,ledger,model,mean,arm,state,receipts):
    loop=core.spiking_language_loop;old=loop.decoder_input;orig=core._language_token_components
    rng=np.random.default_rng(3902);sham=np.zeros_like(mean)
    for lo,hi in ((0,64),(64,128),(128,384),(384,512),(512,516)):
        sham[lo:hi]=mean[lo:hi][rng.permutation(hi-lo)]*rng.choice([-1,1],hi-lo);require(np.isclose(np.linalg.norm(sham[lo:hi]),np.linalg.norm(mean[lo:hi]),rtol=0,atol=1e-12),"block dose match")
    @functools.wraps(orig)
    def component(q,prefix,pos,*args,**kw):
        state['position']=int(pos);state['actual_q']=q.detach().cpu().contiguous().numpy().copy();state['prefix']=list(prefix)
        return orig(q,prefix,pos,*args,**kw)
    def decoder(vector):
        y=old(vector);row=state.get('row');q=state.get('source_q');aq=state.get('actual_q')
        if arm=='stock' or state.get('position')!=0 or not loop.last_spike_nonzero or row is None or q is None or aq is None or not np.array_equal(q,aq) or AddressLedger.key(row,q) not in ledger.keys or model==0:return y
        require(y.shape==(516,) and y.dtype==torch.float32 and bool(torch.isfinite(y).all()),'actual native read')
        require(arm in ('ledger_mean','ledger_block_sham'),'known intervention arm')
        d=mean if arm=='ledger_mean' else sham
        out=y+torch.from_numpy(d.astype('<f4')).to(y)
        receipts.append(dict(position=0,prefix=state['prefix'],row=row,qsha=sha(q.tobytes()),before_sha=sha(y.detach().cpu().contiguous().numpy().tobytes()),after_sha=sha(out.detach().cpu().contiguous().numpy().tobytes()),norm=float(np.linalg.norm(d)),block_norms=[float(np.linalg.norm(d[lo:hi]))for lo,hi in ((0,64),(64,128),(128,384),(384,512),(512,516))],eventful=True))
        return out
    with h.rn.ar.hook(core,'_language_token_components',component),h.rn.ar.hook(loop,'decoder_input',decoder):yield

def candidate_panel(core,kit,gate,legacy,witnesses,rows,instances,panel,keys,emit,guard,asset_sha,ledger,models,oldmeta,arm):
    _,_,_,GenerationCase,score_raw,nr,observe=kit;out={};st=h.owner_stamp(core,nr,panel,gate,asset_sha)
    with nr.ExternalEvaluationBackupCache()as cache:
        for k in keys:
            guard();s=legacy[k];row=rows[k];log=[];tr=[];state={};before=int(core.chemistry.tick)
            model,mean=models[oldmeta[k]['dyad']] if k in oldmeta else next(iter(models.values()))
            def source_log(z):
                log.append(z)
                if z['stage']=='v17_source_selected':state['row']=z['selected_row'];state['source_q']=raw(z['postcleanup'],64)
            ref=GenerationCase(row['key'],row['key'],row['prompt'],(row['response']or'diagnostic-only',))
            with core.evaluation_context(external_backup_cache=cache):
                with gate.scope(),h.NativeSourceScope(core,gate,[s],witnesses,'source_cue',source_log,training=False,wave=0,allow_known_rowless_read=True,experimental_token=h.EXPERIMENT_TOKEN,instances=instances).scope(),intervention(core,ledger,model,mean,arm,state,tr),h.rn.cap.observe_source(core,'stock')as events,observe(core,[],list(range(h.VOCAB)),1)as(ranks,recs):
                    gen=core.pure_neural_generate_response(row['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,recs,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=h.EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=h.VOCAB);actual.update(check)
            require(h.owner_stamp(core,nr,panel,gate,asset_sha)==st,'exact native owner/W/clock rollback')
            target=panel.targets[k].tokens;exact=actual['decision_ids']==list(target)and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==row['response']
            p=dict(stage='v39b_actual_free',tag=arm,source_instance_sha=k,source_id=row['key'],category=row['category'],expected=list(target),actual=actual,ranks=ranks,receipts=recs,events=events,source_receipts=log,exact=exact,owner=st.__dict__,transport=tr,target_output_authority=False,teacher_forced=False)
            emit(p);out[k]=p
    return out

def report(pre,stock,arm,B):
    A=set(pre);ret=[k for k in A if pre[k]['exact']];require(ret,'acquired A denominator')
    def count(keys,d):return dict(n=len(keys),exact=sum(d[k]['exact'] for k in keys),first=sum(bool(d[k]['ranks'] and d[k]['ranks'][0]['eventful'] and d[k]['ranks'][0]['winner']==d[k]['expected'][0])for k in keys),eos=sum(d[k]['actual']['learned_eos']for k in keys))
    # Compare stock and intervention B actual score/physical hashes (not just decision).
    def fingerprint(z):return ([r.get('score_f32_sha256') for r in z['ranks']],[(r['tick'],r['input']['sha256'],r['spikes']['sha256'],r['mesh']['sha256'])for r in z['events']if r['stage']=='physical'],z['actual']['decision_ids'])
    return dict(A_prior_acquired=len(ret),A_retained=count(ret,arm),A_all=count(A,arm),B=count(B,arm),B_stock_identical=sum(fingerprint(stock[k])==fingerprint(arm[k]) for k in B),B_transport=sum(bool(arm[k].get('transport'))for k in B),A_transport=sum(bool(arm[k].get('transport'))for k in A),old_exact_sources=[k for k in ret if arm[k]['exact']])

def run(a,emit):
    kit=h.rn.ar.source(a.repo,a.assets);_,Flat,_,_,_,nr,_=kit;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3200000 and h.rn.ar.available()>=1572864,'bounded disposable native owner')
    guard();core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);initial=None
    try:
        core.spiking_language_loop.ensure_tokens(list(range(h.VOCAB)));nr.check_vocab(core,list(range(h.VOCAB)));panel=h.build_panel(lambda raw:h.tokenize_actual(core,raw));legacy,rows,instances=h.source_rows(panel);witnesses={s.source_id:h.expanded_witness(core,s)for s in legacy.values()};asset_sha=h.H({n:h.sha((a.assets/'data/gpt2'/n).read_bytes())for n in ('vocab.json','merges.txt')});gate=h.Gate(core,tuple(legacy.values()),'keyed',emit,capacity=128,key_fn=h.key,parse_fn=h.parse)
        def snapshot():return (core.export_runtime_state(),h.owner_stamp(core,nr,panel,gate,asset_sha),tuple(frozenset(r)for r in gate.rows),torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        def restore(s):
            core.load_runtime_state(s[0],remove_missing_attributes=True);torch.set_rng_state(s[3]);random.setstate(s[4]);np.random.set_state(s[5]);gate.rows=[set(r)for r in s[2]];require(h.owner_stamp(core,nr,panel,gate,asset_sha)==s[1],'exact original owner restore')
        def checkpoint(label):
            snap=snapshot();path=a.checkpoint_dir / (label+'.pt');tmp=path.with_suffix('.tmp');torch.save({'schema':'blue-v39b-disposable-owner-v1','seed':a.seed,'registry':panel.source_registry_sha,'snapshot':snap},tmp);tmp.replace(path)
            digest=hashlib.sha256();
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
            emit(dict(stage='v39b_checkpoint',label=label,bytes=path.stat().st_size,sha256=digest.hexdigest(),owner=snap[1].__dict__,disposable=True));return snap
        initial=snapshot();A=panel.A;B=panel.Btrain+panel.Bheld
        emit(dict(stage='v39b_start',seed=a.seed,registry=panel.source_registry_sha,owner=initial[1].__dict__,torch=torch.__version__,A_schedule='fixed A192, extension to A288 only if gate fails',B_schedule='fixed B96 ordinary',arms=ARMS))
        pre=h.panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-pristine',True,asset_sha)
        require(not all(z['exact']for z in pre.values()),'nontrivial prior')
        old=None
        for w in range(1,10):
            h.train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,h.fixed_A_extended(panel,w),w,emit,guard)
            if w not in (6,9):continue
            old=h.panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A'+str(w*32),True,asset_sha)
            # At least 12 genuine exact previously wrong, including four grammar cases; report partial denominator.
            n=sum(z['exact'] and not pre[k]['exact'] for k,z in old.items());ng=sum(z['exact'] and not pre[k]['exact'] and z['category']=='A_grammar' for k,z in old.items());ok=n>=12 and ng>=4 and all(z['ranks'][0]['eventful'] for z in old.values())
            emit(dict(stage='v39b_A_gate',wave=w,exact=sum(z['exact']for z in old.values()),new=n,grammar_new=ng,qualified=ok))
            if ok:break
        if not ok:restore(initial);emit(dict(stage='terminal',status='A_NOT_QUALIFIED_NO_B',seed=a.seed,original_restore=True,B_started=False));return
        checkpoint('A-acquired');WA=core.spiking_language_loop.w_projector.detach().cpu().contiguous().clone();Bpre=h.panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B-before',True,asset_sha)
        for i in (1,2,3):h.train_A_wave(core,kit,gate,legacy,witnesses,rows,instances,panel,h.fixed_B(panel,i),w+i,emit,guard)
        checkpoint('B96-owner');WB=core.spiking_language_loop.w_projector.detach().cpu().contiguous().clone()
        stockA=h.panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,A,'source_cue',emit,guard,'A-after-B',True,asset_sha)
        try:ledger,models,oldmeta,details=make_models(core,nr,old,stockA)
        except (RuntimeError,ValueError) as e:restore(initial);emit(dict(stage='terminal',status='TRANSPORT_GEOMETRY_NOT_QUALIFIED',seed=a.seed,reason=str(e),original_restore=True,B_started=True));return
        emit(dict(stage='v39b_frozen_transport',models=details,ledger_addresses=len(ledger.keys),output_authority=False,phase_scope='actual pos0 only'))
        endpoint_factorial(core,nr,old,stockA,WA,WB,models,oldmeta,emit);del WA,WB
        # Prioritize the complete old panel before long B evaluation. Every arm starts at the same exact B96 owner.
        oldarms={}
        for arm in ARMS[1:]:
            oldarms[arm]=candidate_panel(core,kit,gate,legacy,witnesses,rows,instances,panel,A,emit,guard,asset_sha,ledger,models,oldmeta,arm)
            trueprior={k for k in A if old[k]['exact'] and not pre[k]['exact']};emit(dict(stage='v39b_A_arm',arm=arm,genuine_prior=len(trueprior),stock_retained=sum(stockA[k]['exact'] for k in trueprior),retained=sum(oldarms[arm][k]['exact'] for k in trueprior),A_exact=sum(z['exact'] for z in oldarms[arm].values()),A_transport=sum(bool(z['transport']) for z in oldarms[arm].values())))
        stockB=h.panel_read(core,kit,gate,legacy,witnesses,rows,instances,panel,B,'source_cue',emit,guard,'B-after',True,asset_sha);stock={**stockA,**stockB}
        for arm in ARMS[1:]:
            new=candidate_panel(core,kit,gate,legacy,witnesses,rows,instances,panel,B,emit,guard,asset_sha,ledger,models,oldmeta,arm);z={**oldarms[arm],**new};r=report(old,stock,z,B);emit(dict(stage='v39b_arm',arm=arm,**r))
        restore(initial);emit(dict(stage='terminal',status='ACTUAL_V39B_READ_ONLY_COMPLETE',seed=a.seed,original_restore=True,W_changed_by_candidate=False,native_training_candidate=False,release_permitted=False))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=3300);p.add_argument('--checkpoint-dir',type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.checkpoint_dir=a.checkpoint_dir.resolve();a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out,'wt',compresslevel=3)as f:
        def emit(z):
            f.write(json.dumps(z,sort_keys=True,allow_nan=False)+'\n');f.flush()
            if z['stage'] in ('v39b_start','v39b_A_gate','v39b_frozen_transport','v39b_A_arm','v39b_arm','v39b_checkpoint','v39b_endpoint_factorial','terminal','v17d_A_wave_terminal'):print(z['stage'],str({k:v for k,v in z.items()if k not in ('owner','training','source_native_writes','old_exact_sources')})[:3000],flush=True)
        run(a,emit)
