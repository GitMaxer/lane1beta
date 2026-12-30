#!/usr/bin/env python3
"""Prospective actual V14 stock-only owner/read receipt safety harness.
No teacher, learning, policy activation, or native owner in verify-only.
"""
from __future__ import annotations
import argparse,contextlib,functools,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
from unified_kernel_v14 import Kernel,Policy,Runtime,HERE,BASE,EOS
from compact_v7 import compact_inventory
from crossed_v7 import Source,parse
from native_read_v11 import bpe_from_actual
from typed_geometry import require,sha,canon
import run_native as rn
SEED=3677
ARMS=('stock_bare','v14_default','v14_observe','v14_locked_experimental_request')
POLICIES={'v14_default':Policy(),'v14_observe':Policy(source='observe',sidecar=True,chronology='observe'),
          'v14_locked_experimental_request':Policy(source='preserve',sidecar=True,learning='residual',chronology='packed_detached')}
HOOKS={'core':('_prepare_language_query','compute_clause_attractor_poles','clause_content_ids','compute_stimulus_vec64','ca3_sdr_address','encode_text','_prepare_language_sequence','_decoder_query','_language_token_components'),
       'readout':('_compute_cortical_sdr2048','clean_up_stimulus_in_ca3_attractor'),
       'binder':('rewrite_utterance_to_canonical_for_ca3',),'life':('tick',),'loop':('_learn_token','learn')}
def inventory():
    rows=compact_inventory('kind');train=[s for s in rows if s.split in ('fit','cal')]
    cats=('known_relation_paraphrase','new_ordered_role_pair','new_fact_composition','new_verified_attribute_kind')
    known=[next(s for s in rows if s.category==k)for k in cats]
    unref=next(s for s in rows if s.category=='unknown_ref_geometry')
    ungrammar=Source('v14-stock-unknown-grammar',0,b'A parcel sits on the shelf. Report its kind.','heldout','unknown_grammar',-1,'kind')
    pkt=json.loads((BASE/'blue_hmce_research/R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())
    pair=next(r for r in pkt['certificate']['pairs']if r['axis']=='chronology'and r['split']=='heldout')
    by={r['source_id']:r for r in pkt['rows']};chron=[by[pair[x]]for x in ('left','right')]
    cases=[dict(key=s.source_id,kind='v7',source=s,prompt=s.prompt,raw_sha=s.digest,known=True,category=s.category)for s in known]+[
        dict(key=s.source_id,kind='v7',source=s,prompt=s.prompt,raw_sha=s.digest,known=False,category=s.category)for s in (unref,ungrammar)]+[
        dict(key=r['source_id'],kind='chronology',source=r,prompt=r['raw'],raw_sha=r['raw_sha'],known=None,category='chronology_pair_'+str(i))for i,r in enumerate(chron)]
    require(len(train)==48 and len(cases)==8 and len({c['raw_sha']for c in cases})==8 and not{t.digest for t in train}&{c['raw_sha']for c in cases},'fixed independent eight-source inventory')
    return train,cases,pair
def pins():
    p=json.loads((HERE/'V14_STOCK_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact runner/source pin '+k)
    return p
def stamp(core,r):
    return dict(owner=r.nr.digest(core),W=r.nr.data_sha256(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick),
                updates=int(core.spiking_language_loop.total_updates),provider=__import__('native_read_v11').provider_digest(core,r.nr,r.runtime_sha))
def hook_state(core):
    oo={'core':core,'readout':core.dendritic_plateau_readout,'binder':core.role_filler_binder,'life':core._require_life(),'loop':core.spiking_language_loop}
    z={}
    for role,ns in HOOKS.items():
        obj=oo[role];a={}
        for n in ns:
            v=getattr(obj,n);f=getattr(v,'__func__',v)
            # Class method identities compare exact callable objects within the
            # same process; actual subcomponent restore may rebind instance.
            a[n]=(n in vars(obj),f)
        z[role]=a
    return z
def hook_labels(state):
    return {g:{k:dict(instance_override=v[0],callable=getattr(v[1],'__qualname__',type(v[1]).__qualname__))for k,v in z.items()}for g,z in state.items()}
def preflight_occurrences(core,train,cases):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    for s in train:
        b=bpe_from_actual(core,s);require(b.raw==s.raw,'exact train-only enrollment BPE')
    for c in cases:
        s=c['source']
        if c['kind']=='v7':
            b=bpe_from_actual(core,s);c['prompt_ids']=list(b.token_ids);c['occurrence_sha']=b.digest;c['pieces_b64']=[__import__('base64').b64encode(x).decode()for x in b.pieces]
        else:
            ids=list(core.encode_text(s['raw']));require(ids==s['bpe']['ids'],'actual whole chronology BPE')
            pp=[bytes(_GPT2_BYTE_DECODER[q]for q in core._id_to_token_raw[t])for t in ids]
            require(b''.join(pp)==b' '+s['raw'].encode(),'actual chronology byte recon')
            for e in (*s['events'],s['query']):require(list(core.encode_text(e['span']['literal']))==e['standalone_expected_bpe']['ids'],'actual literal standalone chronology BPE')
            c['prompt_ids']=ids;c['pieces_b64']=[__import__('base64').b64encode(x).decode()for x in pp]
    require(len({tuple(c['prompt_ids'])for c in cases})==8,'distinct actual BPE sources')
def bare(core,r,c):
    ids=list(range(50257));before=stamp(core,r)
    ref=r.GenerationCase(c['key'],c['key'],c['prompt'],('diagnostic-only',))
    with core.evaluation_context():
        with rn.cap.observe_source(core,'stock')as events,r.observe(core,[],ids,1)as(ranks,receipts):
            gen=core.pure_neural_generate_response(c['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
        end=int(core.chemistry.tick)
        check=r.nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before['tick'],end_tick=end,max_tokens=2,recovery=1,release=True)
        actual=r.score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before['tick'],max_tokens=2,expected_vocab_count=50257);actual.update(check)
    require(stamp(core,r)==before,'exact bare actual owner/W/tick restore')
    return dict(key=c['key'],raw_sha=c['raw_sha'],actual=actual,ranks=ranks,receipts=receipts,events=events,owner_after=before['owner'],W_after=before['W'])
def signature(p,normalize=False):
    ev=[]
    for e in p['events']:
        # Only known cap caller instrumentation for chronology wrapper.
        ev.append({k:v for k,v in e.items()if not(normalize and e['stage']=='stimulus_vector'and k=='caller')})
    return sha(canon(dict(actual=p['actual'],ranks=p['ranks'],receipts=p['receipts'],events=ev)))
def compare(b,p,allow_chronology_caller=False):
    raw=(signature(b)==signature(p));d=[]
    if not raw:
        require(allow_chronology_caller and len(b['events'])==len(p['events']),'non-chronology actual stock parity differs')
        for i,(x,y)in enumerate(zip(b['events'],p['events'])):
            if x!=y:
                require(x['stage']==y['stage']=='stimulus_vector'and x.get('caller')!=y.get('caller')and
                    {k:v for k,v in x.items()if k!='caller'}=={k:v for k,v in y.items()if k!='caller'},'actual tensor/event difference, not instrumentation caller')
                require(y['caller'][0]=='vec','exact known G13 caller instrumentation only')
                d.append(dict(event=i,stock_caller=x['caller'],monitor_caller=y['caller']))
        require(d and signature(b,True)==signature(p,True),'actual full-score/event/receipt parity outside caller')
    return dict(raw_exact=raw,normalized_exact=raw or bool(d),caller_only_differences=d,raw_bare_sha=signature(b),raw_monitor_sha=signature(p),normalized_sha=signature(p,not raw))
def delivery(c,p,ev,ledger):
    rows=p.get('source_logs',[]);plans=[r for r in rows if r['stage']=='v11_filter_plan'];begin=[r for r in rows if r['stage']=='v11_begin'];fin=[r for r in rows if r['stage']=='v11_physical_receipt']
    require(all(r['stock_ids']==r['actual_ids']and r['stock_sites']==r['actual_sites']for r in plans),'native requested filter gate LOCKED, no occurrence intervention')
    require(not any(r['stage']=='v11_post_cleanup_transport'for r in rows),'no transport')
    require(not any(r['stage']=='chronology_decoder'and r['modified']for r in rows),'no chronology cue modification')
    stage=ledger['physical_kind'];require(ledger['physical_sha']==ev.physical_sha and ledger['eventful']==ev.eventful and ledger['source_transform']is False,'actual V14 evidence/ledger join')
    if fin:
        require(len(fin)==1 and len(begin)==1,'unique V11 actual delivery receipt')
        f=fin[0];q=f['payload'];require(f['cap_verified']and f['physical_sha']==ev.physical_sha==sha(canon(q))and stage=='v11_complete_delivered_occurrences','complete actual V11 receipt hash')
        require(q['raw_sha']==c['raw_sha']and q['source_id']==c['key']and q['source_revision']==ev.revision and q['bpe_receipt']==ev.occurrence_sha and q['evidence']=='native_adapter','actual source/BPE/owner scope receipt')
        require(q['tick_before']==ev.before.tick and q['tick_after']-q['tick_before']==p['actual']['physical_ticks'],'actual delivery physical tick join')
        chosen=[r for r in p['events']if r['stage']=='selected_query']
        require(len(chosen)==1 and chosen[0]['q']['sha256']==q['delivered_query_sha'] and q['output_authority']is False and q['training_authority']is False,'actual selected source q/no authority')
        require(set(q['all_filter_plans'])==set(q['all_filter_deliveries'])and q['all_filter_plans']and all(z['actual_ids']==z['stock_ids']and z['actual_sites']==z['stock_sites']for z in q['all_filter_plans'].values()),'all actually delivered stock occurrence plans')
        if c['known'] is False:require(q['source_status']!='known_source','unknown source never known authority')
        return dict(status='actual_stock_occurrence_receipt',qualified=True,source_status=q['source_status'],plans=list(q['all_filter_plans']),physical_sha=f['physical_sha'])
    # Stock cap is distinct from actual retained occurrence delivery.
    expected=sha(canon({'fixture':False,'source':c['raw_sha'],'events':[r for r in p['events']if r['stage']in ('raw_query','selected_query','preparation','physical','stimulus_vector','ca3_cleanup')]}))
    require(expected==ev.physical_sha and stage=='cap_only_not_delivery_authority','exact cap-only physical proof, not occurrence delivery')
    if ledger['effective']=='stock_fallback':reason='V14 discarded unavailable candidate proof, exact stock fallback'
    elif c['kind']=='chronology':reason='chronology stock witness separate from V11 occurrence plan'
    elif ledger['effective']=='stock':reason='off-policy stock, no V11 occurrence authority requested'
    else:reason='V11 actual complete occurrence proof unavailable; explicit refusal'
    # Report actual V11 refusal, not successful delivery on parity alone.
    return dict(status='cap_only_no_occurrence_authority',qualified=False,reason=reason,scope=ledger['scope_status'],
                reasons=[r.get('reason')for r in rows if r['stage']in ('v11_refusal','v11_physical_receipt_refused','chronology_refused')],physical_sha=ev.physical_sha)
def actual_run(a,emit):
    pinfiles=pins();r=Runtime(a.repo,a.assets);train,cases,chronpair=inventory()
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        f=Fixture(a.repo.resolve(),a.assets.resolve()/'data/gpt2',seed=SEED)
        raw=[s.raw for s in train]+[c['prompt'].encode()for c in cases];ids=[f.tokenize(x)[0]for x in raw]
        require(len(set(ids))==len(ids),'exact distinct preflight BPE')
        for c in cases:
            if c['kind']=='chronology':
                s=c['source'];require(list(f.tokenize(s['raw'].encode())[0])==s['bpe']['ids'],'public asset whole chronology BPE')
                for e in (*s['events'],s['query']):require(list(f.tokenize(e['span']['literal'].encode())[0])==e['standalone_expected_bpe']['ids'],'standalone chronology bytes')
        for pol in POLICIES.values():
            k=Kernel(pol,seed=SEED)
            for s in train:k.register_v7(s)
            for c in cases:
                if c['kind']=='v7':k.register_v7(c['source'])
                else:k.register_chronology(c['source'])
            require(k.enroll_v7([s.source_id for s in train])['qualified'],'fresh seed source-only enrollment preflight')
        print('V14_STOCK_SOURCE_ASSET_RUNTIME_PASS',len(train),len(cases),len(pinfiles),'native_owner_created',False);return
    torch=r.torch;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    start=time.monotonic();require(rn.ar.available()>=3145728,'bounded native owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded V14 stock owner')
    core=r.Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);r.nr.check_vocab(core,ids)
        preflight_occurrences(core,train,cases);owner=stamp(core,r);hooks=hook_state(core)
        def unchanged():
            from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
            require(stamp(core,r)==owner and hook_state(core)==hooks and int(getattr(core,'_evaluation_depth',0))==0,'actual native owner/W/tick/update/provider and hook cleanup exact')
            require_quiescent_prediction_credit(core.spiking_language_loop,'V14 actual read-only rollback')
        emit(dict(stage='start',seed=SEED,runtime=r.runtime_sha,pins=pinfiles,arms=ARMS,owner=owner,hooks=hook_labels(hooks),teacher_targets=0,
            train_source_enrollment=[dict(source=s.source_id,raw_sha=s.digest,split=s.split)for s in train],cases=[{k:v for k,v in c.items()if k!='source'}for c in cases],chronology_pair=chronpair,
            native_gate_activation=False,source='actual read-only stock safety harness'))
        base={}
        for c in cases:
            guard();p=bare(core,r,c);unchanged();base[c['key']]=p
            emit(dict(stage='panel',arm='stock_bare',key=c['key'],panel=p,owner_after=owner))
        outcomes={}
        for arm,pol in POLICIES.items():
            guard();k=Kernel(pol,seed=SEED)
            for s in train:k.register_v7(s)
            for c in cases:
                if c['kind']=='v7':k.register_v7(c['source'])
                else:k.register_chronology(c['source'])
            require(k.enroll_v7([s.source_id for s in train])['qualified'],'actual frozen source-only enrollment without teacher')
            rev=sha(canon(k.source_inventory()));checks=[]
            with k.owner_scope(core,runtime=r)as lease:
                lease.preflight();unchanged();occ=lease.source_occurrence_receipts();occ_sha=sha(canon(occ))
                # Reject before any action: unregistered source, reentrant owner, and
                # attempted registry mutation while live. Ledger unchanged.
                l0=k.ledger_snapshot()['head']
                for label,fn in (('unregistered_source',lambda:lease.read_native('unregistered-v14-source')),
                                 ('registry_live_write',lambda:k.register_v7(train[0])),
                                 ('reentrant_owner',lambda:_reenter(k,core,r))):
                    rejected=False
                    try:fn()
                    except (RuntimeError,ValueError):rejected=True
                    require(rejected and k.ledger_snapshot()['head']==l0,'live refusal without mutation '+label);unchanged();checks.append(label)
                for c in cases:
                    guard();p,ev=lease.read_native(c['key']);unchanged()
                    comp=compare(base[c['key']],p,c['kind']=='chronology'and pol.chronology!='off')
                    l=[z for z in k.ledger_snapshot()['rows']if z['stage']=='native_source_receipt'and z['source']==c['key']]
                    require(len(l)==1 and l[0]['evidence_sha']==ev.digest and ev.actual and ev.before==ev.after,'one actual immutable owner/read evidence')
                    d=delivery(c,p,ev,l[0]);u=lease.uncertainty_receipt(c['key'])
                    require(u['deterministic_authority']is False and u['output_authority']is False and u['positive_probability_hypotheses']is None,'R14 sidecar cannot turn unknown into response')
                    require(sha(canon(lease.source_occurrence_receipts()))==occ_sha and sha(canon(k.source_inventory()))==rev,'source provenance immutable through read')
                    checks.append(d);emit(dict(stage='panel',arm=arm,key=c['key'],panel=p,evidence=dict(source=ev.source_id,revision=ev.revision,sha=ev.digest,
                         before=ev.before.__dict__,after=ev.after.__dict__,physical_sha=ev.physical_sha,occurrence_sha=ev.occurrence_sha,first_read_sha=None if ev.first_read is None else sha(ev.first_read),scope=ev.scope_status),
                         parity=comp,delivery=d,uncertainty=u,ledger_receipt=l[0],owner_after=owner))
                require(not lease.qualify_credit()and not lease.qualify_packed_chronology(),'all native experimental qualification gates remain closed')
                require(sha(canon(lease.source_occurrence_receipts()))==occ_sha,'source provenance unchanged after refused gates');unchanged()
            unchanged();l0=k.ledger_snapshot()['head']
            rejected=False
            try:lease.stamp()
            except (RuntimeError,ValueError):rejected=True
            require(rejected and k.ledger_snapshot()['head']==l0,'stale lease refused without mutation');checks.append('stale_lease')
            # Same-class uninitialized shell: no second native owner allocated. The
            # exact pointer lease must reject before any provider/state access.
            foreign=object.__new__(r.Flat);rejected=False
            try:
                with k.owner_scope(foreign,runtime=r):pass
            except (RuntimeError,ValueError):rejected=True
            require(rejected and not vars(foreign)and k.ledger_snapshot()['head']==l0,'foreign Flat shell refused before state access')
            checks.append('foreign_owner_shell');unchanged()
            st=k.status();require(st['owner_scope']=='idle'and not any(st[x]for x in ('native_source_filter_qualified','native_passive_writer_qualified','native_active_credit_qualified')) and all(not x['enabled']for x in st['reserved'].values()),'all gates locked and owner lease closed')
            ledger=k.ledger_snapshot()
            require(k.verify_ledger(ledger) and sha(canon(k.source_inventory()))==rev and all(not z.get('source_transform',False)for z in ledger['rows']),'exact sidecar source and hash chain, zero transforms')
            d=[x for x in checks if type(x)is dict];outcomes[arm]=dict(stock_parity=len(d),occurrence_deliveries=sum(z['qualified']for z in d),cap_only=sum(not z['qualified']for z in d),refusals=checks[:3]+checks[-2:],ledger_head=ledger['head'])
            emit(dict(stage='arm_terminal',arm=arm,results=outcomes[arm],policy=st,ledger=ledger,source_inventory_sha=rev,source_occurrence_sha=occ_sha,owner_after=owner))
        unchanged()
        emit(dict(stage='terminal',status='COMPLETE_STOCK_PARITY_WITH_EXPLICIT_OCCURRENCE_QUALIFICATION',seed=SEED,native_panels=8*len(ARMS),stock_parity=24,
                  outcomes=outcomes,owner=owner,teacher_updates=0,native_acquisition_claim=False,all_gates_locked=True,wall=time.monotonic()-start))
    finally:core.close()
def _reenter(k,core,r):
    with k.owner_scope(core,runtime=r):pass
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');p.add_argument('--seconds',type=int,default=1200);a=p.parse_args()
    if a.verify_only:require(a.out is None,'verify-only no owner/output');actual_run(a,print)
    else:
        require(a.out is not None,'full receipt required')
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');file.flush()
            try:actual_run(a,emit)
            except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),native_acquisition_claim=False));raise
