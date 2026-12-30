#!/usr/bin/env python3
"""Prospective actual read-only V11 integration parity, fresh3581. No learning/teacher target.
Do not start a full owner unless compute slot authorized by parent.
"""
import argparse,contextlib,dataclasses,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
for p in (BASE/'next_native',BASE/'blue_hmce_native',BASE/'blue_hmce_typed_filter',HERE):sys.path.insert(0,str(p))
from candidate_v10 import CandidateV10,Flags
from native_read_v11 import NativeReadScope,bpe_from_actual,provider_digest
from compact_v7 import compact_inventory
from crossed_v7 import Source,parse,pair_group
from typed_filter import FilterScope
import run_native as rn
from typed_geometry import sha,canon,require
SEED=3581
ARMS=('stock_bare','wrapped_default','sidecar_only','v10_preserve','g8_direct_preserve','v10_sham')
EOS=50256

def inventory():
    rows=compact_inventory('kind');train=[s for s in rows if s.split in ('fit','cal')]
    held=[s for s in rows if s.category in ('new_ordered_role_pair','new_fact_composition')]
    refs=sorted({x for s in train for x in pair_group(s.raw)})
    base=[];groups=set()
    for s in held:
        g=pair_group(s.raw)
        if g not in groups:base.append(s);groups.add(g)
        if len(base)==4:break
    require(len(base)==4,'four actual distinct source pairs')
    out=[];seen={s.raw for s in train}
    for i,src in enumerate(base):
        f=parse(src.raw);p=f.participants[i%2];kind='ref'if i<2 else'mass';span=p.identity if kind=='ref'else p.measurement
        old=span.text(src.raw)
        replacement=next(x for x in refs if x not in pair_group(src.raw))if kind=='ref'else ('5'if old!='5'else'11')
        require(replacement!=old,'actual literal perturbation')
        changed=src.raw[:span.start]+replacement.encode()+src.raw[span.end:]
        require(parse(changed)is not None and changed[:span.start]+src.raw[span.start:span.end]+changed[span.start+len(replacement):]==src.raw,'one exact changed source span')
        for side,raw in [('base',src.raw),('altered',changed)]:
            require(raw not in seen,'independent eval source bytes');seen.add(raw)
            s=Source(f'v11-{kind}-{i}-{side}',0,raw,'heldout','v11_'+kind,-1,'kind')
            out.append(dict(source=s,pair=f'{kind}-{i}',category=kind,side=side,known=True,changed_span=(span.start,span.end),old=old,replacement=replacement))
    raw=base[0].raw;f=parse(raw);sp=f.participants[0].identity
    unknown=raw[:sp.start]+b'R99'+raw[sp.end:]
    for key,raw in [('unknown_ref',unknown),('unknown_grammar',b'Today the parcel remains unknown. Report its kind.')]:
        require(raw not in seen,'unknown source distinct')
        s=Source('v11-'+key,0,raw,'heldout',key,-1,'kind');out.append(dict(source=s,pair=key,category=key,side='control',known=False))
    require(len(out)==10 and len(train)==48,'compact independent source inventory')
    return train,out

def pins():
    p=json.loads((HERE/'V11_SOURCE_PINS.json').read_text())
    for k,h in p.items():require(sha((BASE/k).read_bytes())==h,'exact source pin '+k)
    return p

def compared_signature(actual,ranks,receipts,events):
    return sha(json.dumps(dict(actual=actual,ranks=ranks,receipts=receipts,events=events),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def direct_deliveries(rows):
    return dict(stimulus=[(r['input_ids'],r['delivered_ids'],r['vector_sha'])for r in rows if r['stage']=='actual_native_stimulus'],
                sdr=[(r['delivered_ids'],r['sdr_sha'])for r in rows if r['stage']=='actual_native_sdr'])
def v11_deliveries(rows):
    return dict(stimulus=[(r['given_ids'],r['delivered_ids'],r['vector_sha'])for r in rows if r['stage']=='v11_actual_stimulus'],
                sdr=[(r['delivered_ids'],r['sdr_sha'])for r in rows if r['stage']=='v11_actual_sdr'])

def run(args,emit):
    pinfiles=pins();torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(args.repo.resolve(),args.assets.resolve())
    if args.verify_only:
        train,rows=inventory();print('V11_SOURCE_ASSET_RUNTIME_PASS',len(train),len(rows));return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    start=time.monotonic();require(rn.ar.available()>=3145728,'bounded available memory at owner start')
    def guard():require(time.monotonic()-start<args.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded V11 disposable owner')
    core=Flat(root=args.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        train,rows=inventory();owner_pre=nr.digest(core)
        for r in rows:r['bpe']=bpe_from_actual(core,r['source'])
        require(len({x['bpe'].token_ids for x in rows})==len(rows),'distinct actual BPE')
        owner=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick)
        provider=provider_digest(core,nr,rn.ar.RUNTIME)
        emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,pins=pinfiles,arms=ARMS,owner=owner,W=w,tick=tick,provider_sha=provider,owner_before_BPE=owner_pre,
                  train_source_receipts=[dict(id=s.source_id,raw_sha=s.digest,split=s.split)for s in train],
                  cases=[dict(key=r['source'].source_id,pair=r['pair'],category=r['category'],side=r['side'],known=r['known'],prompt=r['source'].prompt,raw_sha=r['source'].digest,
                              prompt_ids=list(r['bpe'].token_ids),source_bpe_sha=r['bpe'].digest,changed_span=r.get('changed_span'),old=r.get('old'),replacement=r.get('replacement'))for r in rows],teacher_targets=0))
        signatures={};preserve={};parity_count=0;direct_count=0;scope_status={};count=0;cardinality=[]
        for arm in ARMS:
            c=None
            if arm not in ('stock_bare','g8_direct_preserve'):
                flags=Flags(sidecar=arm in ('sidecar_only','v10_preserve','v10_sham'),filter=arm in ('v10_preserve','v10_sham'),
                            filter_mode='sham'if arm=='v10_sham'else'preserve')
                c=CandidateV10(flags);g=c.enroll_v7(train,seed=SEED);require(g['qualified'],'independent V7 source-only enrollment qualified')
            with nr.ExternalEvaluationBackupCache()as cache:
                for r in rows:
                    if arm=='g8_direct_preserve'and not r['known']:continue # direct G8 has different unknown-source scope; no equivalence claim
                    guard();s=r['source'];b=r['bpe'];before=int(core.chemistry.tick);log=[]
                    ref=GenerationCase(s.source_id,r['pair'],s.prompt,('diagnostic-only',))
                    with core.evaluation_context(external_backup_cache=cache):
                        scope=None
                        with contextlib.ExitStack()as stack:
                            if c is not None:scope=stack.enter_context(NativeReadScope(core,c,b,nr.digest,provider,log.append).scope())
                            elif arm=='g8_direct_preserve':stack.enter_context(FilterScope(core,s.raw,parse,'preserve',log.append).scope())
                            with rn.cap.observe_source(core,'stock')as events,observe(core,[],ids,1)as(ranks,receipts):
                                gen=core.pure_neural_generate_response(s.prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                            end=int(core.chemistry.tick)
                            check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True)
                            actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);actual.update(check)
                            if scope is not None:
                                fin=scope.finalize(events,tick_after=end,eventful=bool(ranks and ranks[0]['eventful']))
                                scope_status[fin['stage']]=scope_status.get(fin['stage'],0)+1
                    require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'exact actual owner/W/tick rollback')
                    sig=compared_signature(actual,ranks,receipts,events)
                    if arm=='stock_bare':signatures[s.source_id]=sig
                    if arm in ('wrapped_default','sidecar_only')or(not r['known']and arm in ('v10_preserve','v10_sham')):
                        require(sig==signatures[s.source_id],'actual stock parity changed');parity_count+=1
                    if arm=='v10_preserve'and r['known']:preserve[s.source_id]=(sig,v11_deliveries(log),{x['point']:x for x in log if x['stage']=='v11_filter_plan'})
                    if arm=='g8_direct_preserve':
                        p=preserve[s.source_id];require(sig==p[0]and direct_deliveries(log)==p[1],'actual direct G8 vs V10 preserve differs');direct_count+=1
                    if arm=='v10_sham'and r['known']:
                        prev=preserve[s.source_id][2];now={x['point']:x for x in log if x['stage']=='v11_filter_plan'}
                        require(set(prev)==set(now),'matched G8 source plan points differ')
                        for point in prev:
                            a,bp=prev[point],now[point]
                            require(a['stock_ids']==bp['stock_ids']and len(a['actual_ids'])==len(bp['actual_ids']),'matched actual filter cardinality')
                            cardinality.append(dict(source=s.source_id,point=point,stock=len(a['stock_ids']),preserve=len(a['actual_ids']),sham=len(bp['actual_ids'])))
                    emit(dict(stage='panel',arm=arm,key=s.source_id,pair=r['pair'],category=r['category'],known=r['known'],side=r['side'],actual=actual,ranks=ranks,receipts=receipts,events=events,geometry=log,owner_after=owner,W_after=w,parity_sha=sig))
                    count+=1
            emit(dict(stage='arm_terminal',arm=arm,owner=owner,W=w,tick=tick))
        status='COMPLETE'if scope_status.get('v11_physical_receipt_refused',0)==0 else'COMPLETE_WITH_EXPLICIT_SCOPE_REFUSAL'
        emit(dict(stage='terminal',status=status,seed=SEED,panels=count,stock_exact_parity=parity_count,direct_g8_exact_parity=direct_count,scope_status=scope_status,
                  matched_cardinality=cardinality,owner=owner,W=w,tick=tick,train_ticks=0,wall=time.monotonic()-start,release_permitted=False))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');p.add_argument('--seconds',type=int,default=1200);a=p.parse_args()
    if a.verify_only:require(a.out is None,'verify-only no owner/output');run(a,print)
    else:
        require(a.out is not None,'actual run receipt required')
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
            run(a,emit)
