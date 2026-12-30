#!/usr/bin/env python3
"""G12N prospective new physical-source cohort + native read-only bridge.
Never imported as a native owner. --verify-only preflights; explicit --launch
requires separate owner allocation. No teacher IDs in source carrier/bridge.
"""
from __future__ import annotations
import argparse,base64,collections,contextlib,functools,hashlib,importlib.util,inspect,json,random,resource,textwrap,time
from pathlib import Path
import numpy as np
import novel_read_source as src
import novel_read_teacher as teach
import novel_read_preflight as preflight
import novel_read_bridge as candidate
import g12_native_read_scope as scope

HERE=Path(__file__).resolve().parent;K=HERE.parent;DONOR=K/'blue_hmce_engineering/v22_rolefacts/run_g11.py';DONOR_SHA='29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde'
SEED=src.SEED;EOS=50256;MODE='source_cue';ARMS=('stock','candidate','angle_sham','deranged');MEM_START=5033165;MEM_ACTIVE=1572864;RSS_LIMIT=2936012;SECONDS=7000;RAW_LIMIT=900*1024**2

def req(v,m):
    if not v:raise RuntimeError(m)
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def donor():
    req(hash_bytes(DONOR.read_bytes())==DONOR_SHA,'exact V22/G11 immutable source-cue donor')
    spec=importlib.util.spec_from_file_location('g12n_pinned_g11_donor',DONOR);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);g.verify_pins();return g

def verify(repo,assets):
    g=donor();actual=preflight.run(assets);frozen=json.loads((HERE/'G12N_SOURCE_PROTOCOL.json').read_text());req(json.loads(json.dumps(actual))==frozen,'exact owner-free source roster, BPE, teacher and schedule preflight')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g.rn.ar.source(repo.resolve(),assets.resolve());req(g.rn.ar.RUNTIME=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71','exact historical native runtime')
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    for n in ('_prepare_language_query','_language_token_components','pure_neural_generate_response'):scope.pin_method(Flat,n)
    for n in ('predict','decoder_input','cortical_features','_event_code'):scope.pin_method(CoincidenceLanguageLoop,n)
    req(hash_bytes(inspect.getsource(inspect.unwrap(SpikingLanguageLoop.predict)).encode())==scope.METHOD_PINS['base_predict'],'exact native parent W score method')
    return g,(torch,Flat,Pair,GenerationCase,score_raw,nr,observe),frozen

@contextlib.contextmanager
def gate_emit(gate,emit):
    old=gate.emit;gate.emit=emit
    try:yield
    finally:gate.emit=old

@contextlib.contextmanager
def source_adapter(g):
    # Process-local donor source grammar only, never modifies donor file or
    # native source. Actual source cue/readout writer code remains G11.
    old={n:getattr(g,n)for n in ('literal','source_key','source_bpe')}
    try:
        g.literal=src.literal;g.source_key=src.source_key;g.source_bpe=src.source_bpe;yield
    finally:
        for n,v in old.items():setattr(g,n,v)

def cache_state(core,nr,include_decoded=True):
    # Actual native runtime snapshot includes BPE cache and other persistent
    # cache fields. Derived decoded-token cache is documented excluded and
    # cleared by normal native rollback; explicitly check it too.
    st=core.export_runtime_state(reuse_tensors=True,versions={});cs=st['core'];d={k:cs[k]for k in ('_vec64_cache','_tdr_index_cache','_apical_episode_cache')if k in cs};d['bpe']=st['bpe_cache']
    if include_decoded:d['decoded_token_cache']=dict(getattr(core,'_decoded_token_cache',{}))
    return nr.data_sha256(d)

def normalize_native_derived_cache(core,nr,emit):
    # One explicit zero-physical-tick native no-op evaluation. Normal native
    # rollback clears its non-checkpointed derived decode cache. Do not edit
    # cache values manually or disguise a model-state change.
    owner=nr.digest(core);clock=int(core.chemistry.tick);w=scope.t_sha(core.spiking_language_loop.w_projector);cache=cache_state(core,nr,False);rng=scope.rng_sha();before=len(getattr(core,'_decoded_token_cache',{}))
    with core.evaluation_context(external_backup_cache=None,strict_content=True):pass
    req(nr.digest(core)==owner and int(core.chemistry.tick)==clock and scope.t_sha(core.spiking_language_loop.w_projector)==w and cache_state(core,nr,False)==cache and scope.rng_sha()==rng and not getattr(core,'_decoded_token_cache',{}),'exact native no-op rollback, documented derived cache empty')
    emit(dict(stage='native_noop_cache_boundary',owner=owner,W_sha=w,clock=clock,derived_decode_entries_before=before,derived_decode_entries_after=0,persistent_cache_sha=cache,physical_ticks=0))

def make_rank_observer(nr,g,bridge_receipts):
    """Independent actual score receipt observer. Original verifies window,
    ledger, full vocabulary and EOS. Alter only feature fingerprint and exact
    linear comparison to the actual captured used read at pos0. No second
    intervention or score substitution, no target read into bridge.
    """
    import torch
    s=textwrap.dedent(inspect.getsource(nr.observe_rank));req(hash_bytes(s.encode())==g.rn.ar.OBSERVER_SHA,'exact original native rank observer source')
    replacements={
      'def observe_rank(core,case,ids,recovery):':'def observe_rank(core,expected_ids,ids,recovery):',
      'expected=[case.target,core.eos_token_id]':'expected=list(expected_ids)',
      'core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features)))':'_actual_used_read(core,position)))',
      'rows.append(row)':'row.update(_position_score_observation(core,position,logits,target,event)); rows.append(row)',
    }
    for a,b in replacements.items():req(s.count(a)==1,'unique exact source-only rank observer seam');s=s.replace(a,b,1)
    def used(core,pos):
        loop=core.spiking_language_loop
        if int(pos)!=0:return loop.decoder_input(loop.last_features)
        q=[r for r in bridge_receipts if r['stage']=='native_read_bridge_pos0'];req(len(q)==1,'one actual pos0 decoder used-read certificate');q=q[0];r=q['actual_used_read'];b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.float32)
        req(a.shape==(516,)and np.isfinite(a).all()and hash_bytes(b)==r['sha256']==q['used_read_sha']and scope.t_sha(loop.last_features)==q['native_features_sha']and scope.t_sha(loop.w_projector)==q['W_sha'],'actual native W/unchanged raw read and actual used-read bytes')
        return torch.from_numpy(a.copy()).to(loop.last_features)
    def score(core,pos,logits,target,event):
        read=used(core,pos);loop=core.spiking_language_loop
        if event:
            direct=(read.to(loop.w_projector)@loop.w_projector).to(logits);req(torch.allclose(direct,logits,atol=2e-6,rtol=2e-6),'actual native linear score from exact used read');err=float((direct-logits).abs().max())
        else:err=None
        b=logits.detach().cpu().contiguous().numpy().tobytes();req(len(b)==50257*4 and bool(torch.isfinite(logits).all()),'actual native full vocabulary score bytes')
        if int(pos)==0:req([r['score_sha']for r in bridge_receipts if r['stage']=='native_read_bridge_pos0']==[hash_bytes(b)],'native predict actual full score bytes equal distribution receipt')
        return dict(native_linear_max_abs_error=err,score_f32_sha256=hash_bytes(b),score_f32_b64=base64.b64encode(b).decode(),target_eos_margin=float(logits[target]-logits[core.eos_token_id])if event and target is not None and target!=core.eos_token_id else None)
    env=dict(vars(nr));env.update(_actual_used_read=used,_position_score_observation=score);exec(compile(s,'<G12N exact native used-read rank observer>','exec'),env);return env['observe_rank'],hash_bytes(s.encode())

def decode_receipt(r):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).copy();req(a.shape==tuple(r['shape'])and hash_bytes(b)==r['sha256']and np.isfinite(a).all(),'actual native tensor receipt bytes');return a

def obs(row,raw):
    rr=[r for r in row['bridge']if r['stage']=='native_read_bridge_pos0'];req(len(rr)==1,'actual onset bridge receipt');r=rr[0]
    from g12_read_bridge import Observation
    return Observation(raw,row['owner_after'],r['row'],decode_receipt(r['actual_selected_q']),decode_receipt(r['actual_native_read']),r['eventful'])

def probe(core,gate,g,S,x,roster,authority,model,mode,nr,GenerationCase,score_raw,emit,guard,tag):
    import torch
    guard();loop=core.spiking_language_loop;owner=nr.digest(core);W=scope.t_sha(loop.w_projector);history=scope.t_sha(loop.last_features);clock=int(core.chemistry.tick);rng=scope.rng_sha();cache=cache_state(core,nr);prov=gate.row_digest();scope.require_quiescent_prediction_credit(loop,'G12N native probe entry')
    req(getattr(core,'_evaluation_depth',0)==0 and not getattr(core,'_decoded_token_cache',{}),'actual no-op normalized cache boundary and no nested eval')
    source=next(s for s in S if s.source_id==x['key']);raw=source.raw;novelty=None if model is None else model.novelty;provider=None if model is None else model.transport
    d=scope.ReadDecision(roster,raw,owner,src.route,authority,novelty,mode,provider)
    bridges=[];geo=[];expected=list(x['response_ids'])+[EOS]if x['response']is not None else[];ref=GenerationCase(x['key'],x['key'],x['prompt'],(x['response']or'diagnostic-only',));observe,observer_sha=make_rank_observer(nr,g,bridges);complete=False
    try:
        with core.evaluation_context(external_backup_cache=None,strict_content=True):
            with gate_emit(gate,geo.append),gate.scope(),g.source_scope(core,gate,S,MODE,geo.append,False),g.rn.cap.observe_source(core,'stock')as events,observe(core,expected,list(range(50257)),1)as(ranks,receipts),scope.NativeReadScope(core,d,nr.digest,lambda c:gate.row_digest(),bridges.append).attach():
                gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
            end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=clock,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-clock,max_tokens=2,expected_vocab_count=50257);actual.update(checked)
        complete=True
    finally:
        scope.require_quiescent_prediction_credit(loop,'G12N native probe restore');req(core.spiking_language_loop is loop and nr.digest(core)==owner and scope.t_sha(loop.w_projector)==W and scope.t_sha(loop.last_features)==history and int(core.chemistry.tick)==clock and scope.rng_sha()==rng and cache_state(core,nr)==cache and gate.row_digest()==prov,'exact native owner/W/history/clock/RNG/cache/provenance rollback after actual read')
        if not complete:emit(dict(stage='native_probe_failed_after_rollback',key=x['key'],mode=mode,tag=tag,owner=owner,W=W,raw_bridge_receipts=bridges,raw_source_geometry=geo,release_permitted=False))
    exact=bool(actual['decision_ids']==expected and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==x['response'])if expected else None
    physical=[e for e in events if e['stage']=='physical'];req([e['tick']for e in physical]==list(range(clock+1,end+1)),'complete actual source physical capture')
    rr=dict(stage='panel',tag=tag,mode=mode,key=x['key'],cohort=x['cohort'],phase=x['phase'],split=x['split'],actual=actual,expected=expected if expected else None,exact=exact,ranks=ranks,receipts=receipts,events=events,geometry=geo,bridge=bridges,observer_clone_sha=observer_sha,owner_after=owner,W_after=W,history_after=history,clock_after=clock,RNG_after=rng,cache_after=cache,provenance_after=prov)
    emit(rr);return rr

def native_parity(a,b,stock=False):
    def first(x):return next(r for r in x['bridge']if r['stage']=='native_read_bridge_pos0')
    x,y=first(a),first(b);req(all(x[k]==y[k]for k in ('q_sha','row','native_read_sha','eventful','W_sha','history_sha'))and a['owner_after']==b['owner_after']and a['W_after']==b['W_after'],'same actual first physical read/anchor/W prior to candidate')
    def physical(x):return [e for e in x['events']if e['stage']in ('preparation','selected_query')or e['stage']=='physical'and (e['prep']or e['position']==0)or e['stage']=='decoder_component'and e['pos']==0]
    req(physical(a)==physical(b),'exact actual preparation/first decoder physical routing, spike/Mesh tensors before score intervention')
    if stock:req(a['actual']==b['actual']and a['ranks']==b['ranks']and a['receipts']==b['receipts']and x['used_read_sha']==y['used_read_sha'],'exact observe/stock or safety response/full scores/receipts parity')

class WriterLedger:
    def __init__(self):self.pending=collections.defaultdict(list);self.pairs=[]
    def add(self,r):
        if r['stage']=='relation_write':self.pending[r['source']].append(r)
        elif r['stage']=='ca3_write':
            q=self.pending[r['key']];req(q,'actual native CA3 writer needs prior source provenance join');self.pairs.append((q.pop(0),r))
    def complete(self,n):req(len(self.pairs)==n and all(not rows for rows in self.pending.values()),'actual complete source-native writer joins')

def train_phase(core,Flat,Pair,rows,S,g,gate,nr,ledger,phase,emit,guard):
    totals=[]
    for wave in (1,2,3):
        guard();data=teach.schedule(rows,phase,wave);p=g.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
        def log(r):ledger.add(r);emit(dict(r,phase=phase,wave=wave))
        with gate_emit(gate,log),gate.scope([x['key']for x in data]),g.source_scope(core,gate,S,MODE,log,True),g.rn.a2917.observe_training(core,Flat,'stock',data,wave,log,nr,guard):t=g.rn.ar.train(core,Pair,data,wave,p,log,guard)
        req(t['physical_ticks']==320 and len(p.rows)==64,'32 actual native teacher lessons, 320 ticks,64 positions')
        d=dict(stage='dose_summary',phase=phase,wave=wave,lessons=len(data),physical_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_W_applied_norm_sum=sum(float(r['w_applied'])for r in p.rows),actual_mesh_vector_encoder_applied_norm_sum=sum(float(r['actual_applied_norm'])for r in p.rows),actual_temporal_applied_norm_sum=sum(float(r['temporal_applied'])for r in p.rows),actual_mesh_applied_norm_sum=sum(float(r['mesh_applied'])for r in p.rows));totals.append(d);emit(d)
    return totals

def run(a,emit):
    req(a.seed==SEED and a.launch,'exact preregistered seed and explicit allocated owner launch');g,helpers,frozen=verify(a.repo,a.assets);torch,Flat,Pair,GenerationCase,score_raw,nr,_=helpers;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);req(g.rn.ar.available()>=MEM_START,'strict native start floor')
    start=time.monotonic()
    def guard():req(time.monotonic()-start<SECONDS and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=RSS_LIMIT and g.rn.ar.available()>=MEM_ACTIVE,'bounded native owner wall/RSS/memory')
    S=src.inventory('A')+src.inventory('B');base=teach.rows(S);roster=scope.FrozenSourceRoster(scope.SourcePlan(s.raw,src.cohort(s)if s.phase=='A'else'safety')for s in S);raw_by={s.source_id:s.raw for s in S}
    with source_adapter(g):
        core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
        try:
            ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);rows=g.rn.ar.freeze(core,base);f={r['key']:r for r in frozen['source_rows']}
            req(all(list(x['prompt_ids'])==f[x['key']]['prompt_ids']and list(x['response_ids'])==f[x['key']]['response_ids']for x in rows),'actual owner BPE exact preflight')
            req(all(src.source_bpe(core,s)[1]==f[s.source_id]['source_witness']for s in S),'actual owner exact source BPE span witnesses')
            req(int(core.chemistry.tick)==0 and len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and getattr(core,'ca3_contrast_memory',None)is None,'actual pristine native owner without alternate memory')
            emit(dict(stage='start',seed=a.seed,runtime=g.rn.ar.RUNTIME,source_protocol_sha=hash_bytes((HERE/'G12N_SOURCE_PROTOCOL.json').read_bytes()),owner=nr.digest(core),W_sha=scope.t_sha(core.spiking_language_loop.w_projector),mode=MODE,source_roster_sha=roster.digest,arms=ARMS,source_rows=frozen['source_rows']))
            gate=g.Gate(core,S,'keyed',lambda r:None,capacity=128,key_fn=src.source_key,parse_fn=src.literal);ledger=WriterLedger()
            # Gate's actual writer callback must join the exact per-wave sink.
            # train_phase updates gate.emit for every wave without changing
            # native method or any teacher geometry.
            a_dose=train_phase(core,Flat,Pair,rows,S,g,gate,nr,ledger,'A',emit,guard);ledger.complete(96);normalize_native_derived_cache(core,nr,emit);a_owner=nr.digest(core);auth_a=scope.RowAuthority.from_actual_writes(core,a_owner,raw_by,src.route,ledger.pairs)
            A=[x for x in rows if x['phase']=='A'];B=[x for x in rows if x['phase']=='B'];prior={}
            for x in A:prior[x['key']]=probe(core,gate,g,S,x,roster,auth_a,None,'observe',nr,GenerationCase,score_raw,emit,guard,'post_A')
            old=[x['key']for x in A if prior[x['key']]['exact']is True];strict=len(old)==48;emit(dict(stage='actual_acquired_A',exact_known=len(old),strict_A=strict,old_pool=old,owner=a_owner,authority_sha=auth_a.digest))
            if not old:emit(dict(stage='terminal',status='UNQUALIFIED_NO_GENUINE_ACQUIRED_A',release_permitted=False));return
            b_dose=train_phase(core,Flat,Pair,rows,S,g,gate,nr,ledger,'B',emit,guard);ledger.complete(192);normalize_native_derived_cache(core,nr,emit);b_owner=nr.digest(core);auth_b=scope.RowAuthority.from_actual_writes(core,b_owner,raw_by,src.route,ledger.pairs)
            post={};pairs=[]
            # Complete actual train-only bridge fit/cal before reading post-B
            # held geometry or using prior held evaluation metadata.
            for x in A:
                if x['cohort']not in ('fit','cal'):continue
                k=x['key'];post[k]=probe(core,gate,g,S,x,roster,auth_b,None,'observe',nr,GenerationCase,score_raw,emit,guard,'post_B_TRAIN');pairs.append((x['cohort'],obs(prior[k],raw_by[k]),obs(post[k],raw_by[k])))
            model=candidate.SourceReadBridge(pairs,auth_a,auth_b,a.seed);model_sha=model.digest;emit(dict(stage='bridge_frozen_before_held',snapshot=model.snapshot,digest=model.digest,physical_novelty_ledger=None if model.novelty is None else model.novelty.digest,rejections=dict(model.rejections),qualified_charts=sum(x[0]['qualified']for x in model.cal.values()),all_train_endpoints=32))
            held_status={};eligible=[]
            for x in A:
                if x['cohort']in ('fit','cal'):continue
                k=x['key'];post[k]=probe(core,gate,g,S,x,roster,auth_b,None,'observe',nr,GenerationCase,score_raw,emit,guard,'post_B_held_or_safety');pa,pb=obs(prior[k],raw_by[k]),obs(post[k],raw_by[k]);key=src.route(pb.raw);current_novel=model.physical_inventory(pb);prior_novel=model.physical_inventory(pa)['physical_novel']
                if model.novelty is not None:req(model.novelty.assess(pb)['physical_novel']==current_novel['physical_novel']and model.novelty.prior_novel(pa)==prior_novel,'active novelty ledger equals all observed TRAIN states')
                qualified=bool(model.novelty is not None and x['cohort']=='held'and prior_novel and current_novel['physical_novel']and candidate.pair_valid(pa,pb,auth_a,auth_b));why='no_genuine_paired_physical_novelty_or_exclusive_anchor'
                if qualified:
                    proposal,why=model.transport(pb);qualified=proposal is not None and why=='admitted_detached'
                held_status[k]=dict(qualified=qualified,prior_physical_novel=prior_novel,current_novelty=current_novel,exclusive_prior=auth_a.admits(pa.row,key),exclusive_current=auth_b.admits(pb.row,key),stable_q_row=pa.row==pb.row and np.array_equal(pa.q,pb.q),reason=why)
                if qualified:eligible.append(x)
            emit(dict(stage='physical_held_gate',eligible=[x['key']for x in eligible],known_held=16,actual_known_held_prior_novel=sum(held_status[x['key']]['prior_physical_novel']for x in A if x['cohort']=='held'),actual_known_held_current_novel=sum(held_status[x['key']]['current_novelty']['physical_novel']for x in A if x['cohort']=='held'),details=held_status,bridge_digest=model_sha))
            # Fixed B/unknown safety sample: full 20 B held+safety baseline;
            # four known B and all4 unknown plus four A unknown actual parity
            # when a legitimate paired TRAIN ledger exists. No bridge changes.
            safe_B=[x for x in B if x['cohort']in ('held','safety')];bpost={}
            for x in safe_B:bpost[x['key']]=probe(core,gate,g,S,x,roster,auth_b,None,'observe',nr,GenerationCase,score_raw,emit,guard,'B_held_safety')
            safety=[x for x in A if x['cohort']=='safety']+[x for x in safe_B if x['cohort']=='safety']+[x for x in safe_B if x['cohort']=='held'and x['template']==4][:4]
            if model.novelty is not None:
                for x in safety:
                    st=post[x['key']]if x['phase']=='A'else bpost[x['key']];alt=probe(core,gate,g,S,x,roster,auth_b,model,'candidate',nr,GenerationCase,score_raw,emit,guard,'safety_candidate_exact_stock');native_parity(st,alt,stock=True);req(not next(r for r in alt['bridge']if r['stage']=='native_read_bridge_pos0')['held_physical_eligible'],'safety not held efficacy')
            results={}
            for x in eligible:
                k=x['key'];rr={}
                for arm in ARMS:
                    q=probe(core,gate,g,S,x,roster,auth_b,model,arm,nr,GenerationCase,score_raw,emit,guard,'qualified_held_read_only');native_parity(post[k],q,stock=arm=='stock');rr[arm]=q
                z=[next(r for r in rr[m]['bridge']if r['stage']=='native_read_bridge_pos0')for m in ARMS[1:]];req(all(q['held_physical_eligible']and q['status']=='admitted_native_read_proposal'for q in z),'all three matched candidate/source controls actually activated')
                # Actual output assessed after selection, never selects chart or eligible held.
                results[k]=dict(source_key=list(src.route(raw_by[k])),prior_exact=prior[k]['exact'],stock=rr['stock']['exact'],candidate=rr['candidate']['exact'],angle_sham=rr['angle_sham']['exact'],deranged=rr['deranged']['exact'],actual_ids={m:rr[m]['actual']['decision_ids']for m in ARMS},actual_eventful={m:rr[m]['ranks'][0]['eventful']for m in ARMS},actual_learned_eos={m:rr[m]['actual']['learned_eos']for m in ARMS})
            req(model.fingerprint()==model_sha and nr.digest(core)==b_owner,'frozen candidate and same actual post-B owner after every read')
            acquired=[v for v in results.values()if v['prior_exact']];metrics={m:sum(v[m]is True for v in acquired)for m in ARMS};qualified=bool(len(acquired)>=2 and len({v['source_key'][2]for v in acquired})>=2 and len({v['source_key'][1]for v in acquired})==2 and metrics['candidate']>max(metrics[m]for m in ('stock','angle_sham','deranged'))and all(not v['stock']or v['candidate']for v in acquired))
            status='COMPLETE_DIAGNOSTIC'if eligible else'UNQUALIFIED_NO_GENUINELY_NOVEL_HELD';emit(dict(stage='terminal',status=status,seed=a.seed,strict_first_A=strict,actual_prior_exact=len(old),qualified_held=len(eligible),previously_acquired_qualified_held=len(acquired),actual_conditional_retention=metrics,source_results=results,mechanism_gain_qualified=qualified,actual_safety_parity_controls=len(safety)if model.novelty is not None else 0,independent_seed_required=True,post_B_owner=b_owner,A_dose=a_dose,B_dose=b_dose,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
        finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--seed',type=int,choices=[SEED]);p.add_argument('--out',type=Path);a=p.parse_args()
    req(a.verify_only!=a.launch,'exactly verify-only (no owner) or explicitly allocated launch')
    if a.verify_only:
        g,helpers,f=verify(a.repo,a.assets);print(json.dumps(dict(owner_allocated=False,source_rows=len(f['source_rows']),runtime=g.rn.ar.RUNTIME,seed=SEED,source_cross=f['source_cross_cohort'],method_pins=scope.METHOD_PINS),sort_keys=True));return
    req(a.out is not None and a.seed==SEED,'explicit fixed source protocol and exclusive output')
    n=0
    with a.out.open('x')as f:
        def emit(r):
            nonlocal n
            line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';n+=len(line.encode());req(n<=RAW_LIMIT,'bounded raw receipt evidence');f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:
            try:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False))
            finally:raise
if __name__=='__main__':main()
