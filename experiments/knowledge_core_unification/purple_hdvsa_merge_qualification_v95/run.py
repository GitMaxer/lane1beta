from __future__ import annotations
import argparse,collections,dataclasses,gzip,json,sys
from pathlib import Path
import numpy as np
import torch
from extract import FIELDS,PINS,req,sha,fsha,canon,tensor
from gate import Observation,FixtureGrant,Gate,row_digest
from pilot_scope import LiteralOccurrence,Registry
from writer import Bank
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256
from registration import Tokenizer
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state

PAIRS=((0,3),(1,4),(2,5),(6,9),(7,10),(8,11))
def from_checkpoint(d):
    b=Bank()
    for k in FIELDS:setattr(b,k,tensor(d[k]))
    b.apical_min_resonance=d['apical_min_resonance']
    req(b.apical_min_resonance==.985 and bool((b.sdr_column_usage>0).all()),'actual positive initial usage/default native apical threshold')
    return b

def same_tensor(a,receipt):
    return torch.equal(a,tensor(receipt)) and sha(a.detach().cpu().contiguous().numpy().tobytes())==receipt['sha256']

def replay_stock(receipt):
    """Actual original training arithmetic only, using observed content IDs/gain."""
    b=from_checkpoint(receipt['initial']);rows=[];counts=collections.Counter()
    for frame in receipt['frames']:
        s=frame['source'];w=frame['stock_training_replay'];q=tensor(s['q'],(64,))
        req(len(b.w_ca3_attractors)==w['n_before'] and data_sha256(b.w_ca3_attractors)==w['bank_before'],'actual writer pre attractor digest')
        if w['old_candidate'] is not None:
            v,i=torch.max(b.w_ca3_attractors@q,dim=0);i=int(i)
            req(i==w['old_candidate'] and float(v)==w['old_cosine'],'actual pre candidate dot/index')
            req(same_tensor(b.w_ca3_attractors[i],w['old_candidate_pole']) and same_tensor(b.w_ca3_sdr[i],w['old_candidate_sdr']),'actual pre candidate row bytes')
            counts['pre_candidate_exact']+=1
        else:req(not len(b.w_ca3_attractors),'actual initial empty')
        i=ReadoutBanks._imprint_ca3_pole(b,q,list(s['stimulus_ids']),list(w['response_content_ids']),w['gain'])
        req(i==w['selected'] and len(b.w_ca3_attractors)==w['n_after'] and data_sha256(b.w_ca3_attractors)==w['bank_after'],'actual native selected row and post attractor digest')
        req(same_tensor(b.w_ca3_attractors[i],w['pole_after']) and same_tensor(b.w_ca3_sdr[i],w['sdr_after']) and float(b.w_ca3_salience[i])==w['salience_after'],'actual native post selected vector/SDR/salience bytes')
        rows.append(dict(wave=s['wave'],lesson=s['lesson'],selected=i,n_before=w['n_before'],n_after=w['n_after'],old_cosine=w['old_cosine'],
                         raw_q_sha=s['q_raw']['sha256'],prepared_q_sha=s['q_prepared']['sha256'],writer_q_sha=s['q']['sha256'],attractor_pre=w['bank_before'],attractor_post=w['bank_after']))
        counts['exact_pre_post_writer']+=1;counts['append' if w['n_after']>w['n_before'] else 'merge']+=1
        if w['n_after']==w['n_before']:
            counts['merge_preserved_pole_bytes']+=int(w['old_candidate_pole']['sha256']==w['pole_after']['sha256'])
            counts['merge_changed_SDR_bytes']+=int(w['old_candidate_sdr']['sha256']!=w['sdr_after']['sha256'])
    final={k:same_tensor(getattr(b,k),receipt['postA'][k]) for k in FIELDS}
    return dict(counts=dict(counts),rows=rows,postA_checkpoint_field_exact=final,actual_observed_stock_wave_summaries=receipt['observed_wave_summaries'],
                postA_bank_digest=b.digest(),actual_initial_state_sha=receipt['initial']['checkpoint']['state_sha'],actual_postA_state_sha=receipt['postA']['checkpoint']['state_sha'])

def subsequence(a,b):
    # Every actual writer stimulus ID is observed in the original ordered prompt;
    # native filter omits some tokens, not reconstructed from external answers.
    it=iter(b)
    return all(any(x==y for y in it) for x in a)

def build_observations(receipt,tok):
    reg=Registry();obs=[]
    for frame in receipt['frames']:
        s=frame['source'];m=s['source'];span=m['source_span'];raw=m['prompt'].encode('utf-8')
        # Native source_span byte bounds describe full BPE token coverage in
        # the historical leading-space tokenized input, not literal raw bounds.
        # Trim ONLY actual leading/trailing whitespace and remove synthetic
        # one-byte prefix; verify original observed source bytes exactly.
        coverage=(b' '+raw)[span['byte_start']:span['byte_end']]
        literal=span['source_text'].encode('utf-8')
        req(coverage.strip()==literal,'actual ordered BPE source support')
        start=span['byte_start']+len(coverage)-len(coverage.lstrip())-1
        end=span['byte_end']-(len(coverage)-len(coverage.rstrip()))-1
        req(raw[start:end]==literal,'exact literal raw interval from observed full BPE support')
        r=LiteralOccurrence('p95-fixture:'+receipt['owner'],m['source']+':'+m['task'],0,f'w{s["wave"]}:{s["key"]}',raw,
                            start,end,m['task'],'ordered-source-hypothesis',span['source_text'])
        full=tuple(m['prompt_ids']);sites,ids=tok.prove(r,full)
        req(sites==tuple(range(span['token_start'],span['token_end'])) and ids==tuple(span['source_tokens']),'exact actual ordered literal source BPE span')
        req(subsequence(s['stimulus_ids'],full),'actual writer stimulus IDs not ordered source subsequence')
        q=tensor(s['q'],(64,));cq=tensor(s['cleanup']['q'],(64,));cs=tensor(s['cleanup']['sdr'],(2048,))
        o=Observation(s['wave'],s['lesson'],s['key'],r,full,sites,ids,tuple(s['stimulus_ids']),q.numpy().tobytes(),cq.numpy().tobytes(),cs.numpy().tobytes())
        reg.add(r);obs.append(o)
    first={o.key:o for o in obs if o.wave==1}
    grants=[FixtureGrant(o,'NEW_HYPOTHESIS',None) if o.wave==1 else FixtureGrant(o,'EQUIVALENT_OBSERVATION',first[o.key]) for o in obs]
    return reg,obs,grants

def stock_source_only(initial,obs):
    b=from_checkpoint(initial);out=[]
    for o in obs:
        n=len(b.w_ca3_attractors);q=o.q
        j=None;sim=None
        if n:sim,j=torch.max(b.w_ca3_attractors@q,dim=0);sim=float(sim);j=int(j)
        i=ReadoutBanks._imprint_ca3_pole(b,q,list(o.stimulus_ids),[],1.)
        out.append(dict(wave=o.wave,lesson=o.lesson,row=i,n_before=n,n_after=len(b.w_ca3_attractors),pre_global_row=j,pre_global_dot=sim))
    return b,out

def refusal(gate,owner,o,grant,reason=None,**kw):
    before=gate.snapshot();x=gate.process(owner,o,grant,**kw)
    req(x['status']=='PENDING' and not x['execution_permitted'] and gate.snapshot()==before,'expected pending without mutation')
    if reason is not None:req(x['reason']==reason,'wrong refusal reason '+x['reason'])
    return x

def candidate(receipt,tok):
    reg,obs,grants=build_observations(receipt,tok)
    # P89 explicitly lacks native source authority. Strict no-grant path must
    # not import historical fixture labels as real source/fact permission.
    strict=Gate(from_checkpoint(receipt['initial']),reg,obs,[])
    for o in obs:refusal(strict,strict.owner,o,None,'NO_EXPLICIT_CURRENT_FIXTURE_GRANT')
    req(not len(strict.rows) and strict.writes==0,'strict actual archive acquired source authority')
    strict_initial_digest=strict.owner.digest();strict.scope.close()
    # Test-only explicit source hypotheses/equivalence declarations fixed before
    # q inspection. No response inputs enter this Gate construction or process.
    gate=Gate(from_checkpoint(receipt['initial']),reg,obs,grants)
    foreign=from_checkpoint(receipt['initial']);counts=collections.Counter();records=[];old_reads=[]
    stock,stock_rows=stock_source_only(receipt['initial'],obs)
    # All actual source packets; per-event exact source IDs are distinct, but
    # later equivalent observations do not create rows automatically.
    # A faithfully issued but semantically wrong policy object must not sneak
    # through just because source packet and grant identity are known. Test
    # independent disposable counterfactual sessions, not mutate live fixture.
    for mode in ('wrong_prior','duplicate_as_new'):
        alternative=list(grants)
        target=obs[12]
        alternative[12]=FixtureGrant(target,'EQUIVALENT_OBSERVATION',obs[3]) if mode=='wrong_prior' else FixtureGrant(target,'NEW_HYPOTHESIS',None)
        alt=Gate(from_checkpoint(receipt['initial']),reg,obs,alternative)
        for j in (0,3):
            req(alt.process(alt.owner,obs[j],alternative[j])['status']=='APPEND','coherent adversary fixture baseline')
        reason='NO_CURRENT_PRIOR_EQUIVALENCE' if mode=='wrong_prior' else 'NEW_EVENT_DOES_NOT_IMPLY_NEW_HYPOTHESIS'
        refusal(alt,alt.owner,target,alternative[12],reason);counts['coherent_'+mode+'_refused']+=1
        alt.scope.close()
    completed=[]
    for o,g,stock_row in zip(obs,grants,stock_rows):
        old=gate.snapshot();prior=len(gate.rows);global_dot=None;global_idx=None
        if prior:
            dot,idx=torch.max(gate.owner.w_ca3_attractors@o.q,dim=0);global_dot=float(dot);global_idx=int(idx)
        unknown=refusal(gate,gate.owner,o,None,'NO_EXPLICIT_CURRENT_FIXTURE_GRANT');counts['missing_grant_refused']+=1
        refusal(gate,gate.owner,o,dataclasses.replace(g),'NO_EXPLICIT_CURRENT_FIXTURE_GRANT');counts['copied_grant_refused']+=1
        wrong=grants[(o.lesson+1)%12] # distinct actual policy object, not authorizing o
        refusal(gate,gate.owner,o,wrong,'NO_EXPLICIT_CURRENT_FIXTURE_GRANT');counts['wrong_role_order_grant_refused']+=1
        copied=dataclasses.replace(o)
        refusal(gate,gate.owner,copied,g,'NO_CURRENT_EXACT_OBSERVATION');counts['copied_observation_refused']+=1
        refusal(gate,foreign,o,g,'FOREIGN_OR_CLOSED_OWNER');counts['foreign_owner_refused']+=1
        # Old scoped source row and full-source score measured around every
        # accepted write; no pretending global usage freeze preserves all reads.
        before_old={x.id:(gate.read(x),gate.read(x,observed_cleanup=True)) for x in completed}
        if o.wave==1:
            refusal(gate,gate.owner,o,g,'INJECTED_STAGE_ROLLBACK',inject_failure=True);counts['injected_rollback']+=1
        x=gate.process(gate.owner,o,g);counts[x['status']]+=1
        if x['status'] in ('APPEND','MERGE'):
            completed.append(o)
            same=gate.snapshot();dupe=gate.process(gate.owner,o,g)
            req(dupe['status']=='REPEAT' and dupe['row']==x['row'] and gate.snapshot()==same,'exact observation idempotence')
            counts['idempotent_registration_repeats']+=1
            for z in completed[:-1]:
                for panel,a,b in [('writer',before_old[z.id][0],gate.read(z)),('cleanup',before_old[z.id][1],gate.read(z,observed_cleanup=True))]:
                    req(a['authority'] and b['authority'] and a['row']==b['row'],'old authorized source row lost')
                    counts['old_'+panel+'_scoped_row_exact']+=1;counts['old_'+panel+'_score_exact']+=int(a['score']==b['score'])
                    old_reads.append(dict(panel=panel,before=a['score'],after=b['score'],old=z.id,new=o.id,row=a['row']))
        else:req(gate.snapshot()==old,'pending changed bank')
        if o.wave==1 and o.lesson in (3,4,5,9,10,11):
            req(global_dot is not None and global_dot>=.985 and x['status']=='APPEND','explicit independent hypothesis split of actual high-similarity reverse source')
            counts['actual_reverse_collision_split']+=1
        record=dict(wave=o.wave,lesson=o.lesson,source_key=o.key,source_ids_sha=sha(canon(o.source_ids)),raw_sha=o.receipt.raw_sha,
                    writer_q_sha=sha(o.q_bytes),global_dot=global_dot,global_row=global_idx,stock_source_only=stock_row,qualified=x)
        records.append(record)
    req(gate.writes==counts['APPEND']+counts['MERGE'] and len(gate.rows)==12,'no automatic extra rows for repeated source exposures')
    # Every actual observed query, including those pending at merge writer,
    # read-only diagnostics under the exact enrolled source scope. Source-selected
    # row is not a trace/answer. Bare path independently measured for aliasing.
    diagnostics=[]
    for o in obs:
        row=gate.entries[o.receipt.key].row
        a=gate.read(o);b=gate.read(o,observed_cleanup=True)
        bare=gate.read(o,stock=True);bare_cleanup=gate.read(o,observed_cleanup=True,stock=True)
        rec=dict(wave=o.wave,lesson=o.lesson,expected_fixture_row=row,writer=a,observed_cleanup=b,bare_writer=bare,bare_observed_cleanup=bare_cleanup)
        for label,d in [('writer',a),('cleanup',b)]:
            counts[label+'_scoped_current_row']+=int(d['authority'] and d['row']==row)
            counts[label+'_scoped_abstain']+=int(not d['authority'])
            counts[label+'_actual_input_native_apical_threshold']+=int(d['actual_input_transformed_row']==row)
            counts[label+'_actual_input_native_apical_refusal']+=int(d['actual_input_transformed_row'] is None)
            counts[label+'_no_native_trace']+=int(d['trace_status']=='no_authority' and d['trace_cue_count']==0)
        counts['writer_bare_current_row']+=int(bare['row']==row);counts['cleanup_bare_current_row']+=int(bare_cleanup['row']==row)
        diagnostics.append(rec)
    # Actual source registry revocation invalidates prior equivalence; no
    # rerouting to geometrically close reverse source or automatic row append.
    first=obs[0];later=obs[12];req(first.key==later.key,'same source exact key')
    reg.revoke(first.id)
    refusal(gate,gate.owner,first,grants[0],'NO_CURRENT_EXACT_OBSERVATION');counts['revoked_first_refused']+=1
    # Later actual equivalent receipt remains current but stored first receipt
    # revoked, so an idempotent replay cannot acquire its old row.
    rr=refusal(gate,gate.owner,later,grants[12]);counts['revoked_prior_equivalence_refused']+=1
    req(rr['reason'] in ('REPLAY_PRIOR_REVOKED','NO_CURRENT_PRIOR_EQUIVALENCE'),'revoked prior detached policy')
    require_no=gate.read(later);req(not require_no['authority'],'revoked first row still grants later scope');counts['revoked_prior_read_abstain']+=1
    # Other equivalent source/key remains available; revoked first row physical
    # vector unchanged, no blanket freeze or reclaim.
    other=gate.read(obs[3]);req(other['authority'] and other['row']==gate.entries[obs[3].receipt.key].row,'independent reverse source lost after revocation')
    # Current source version replacement (same literal bytes, higher version)
    # invalidates old observation; old row must not be used by stale grant.
    z=obs[3];new_receipt=dataclasses.replace(z.receipt,revision=1,occurrence_id='replacement:'+z.id)
    reg.add(new_receipt)
    refusal(gate,gate.owner,z,grants[3],'NO_CURRENT_EXACT_OBSERVATION');counts['stale_version_refused']+=1
    gate.scope.close();refusal(gate,gate.owner,obs[6],grants[6],'FOREIGN_OR_CLOSED_OWNER');counts['closed_scope_refused']+=1
    # Native geometry-only source arm must reproduce original writer row
    # assignments with exact q independent of supplied training content.
    req(all(r['row']==f['stock_training_replay']['selected'] for r,f in zip(stock_rows,receipt['frames'])),'source-only stock geometry selection changed by response content removal')
    # Source-only candidate complete usage accounting includes only accepted
    # registration writes, not idempotent repeats/pending. Compute independent sum.
    expected=tensor(receipt['initial']['sdr_column_usage'])
    for o,r in zip(obs,records):
        if r['qualified']['status'] in ('APPEND','MERGE'):
            s=ReadoutMath.compute_cortical_sdr2048(list(o.stimulus_ids),normalize=False);expected+=(s>0).float()*.25
    req(torch.equal(expected,gate.owner.sdr_column_usage),'exact global usage accounting across accepted source-only writes')
    return dict(scope='counterfactual isolated fixture source-only registration; no native authority, no fact, no learned trace or physical ticks',strict_actual_no_authority_refused=len(obs),strict_actual_bank_unchanged=strict_initial_digest==from_checkpoint(receipt['initial']).digest(),
                counts=dict(counts),records=records,diagnostics=diagnostics,old_reads=old_reads,source_only_stock_final_poles=len(stock.w_ca3_attractors),
                candidate_final_poles=len(gate.rows),candidate_writes=gate.writes,candidate_usage_exact=True,source_only_stock_stock_row_parity=len(obs))
def run(path,assets):
    import ziwago.cognition.language.parts.banks as bmod,ziwago.cognition.language.parts.readout_math as mmod,ziwago.cognition.language.readout as romod,ziwago.organism.trainer_handoff as handoff,pilot_scope,reader,writer,registration,ziwago.app.tokenizer as tokmod
    pins={bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',mmod.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
          romod.__file__:'0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519',handoff.__file__:'feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d',
          pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',registration.__file__:'8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(fsha(p)==h for p,h in pins.items()),'actual pinned source/assets')
    torch.set_num_threads(1);_init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*_worker_bpe_state())
    receipt=json.loads(gzip.decompress(path.read_bytes()))
    req(fsha(path)=='9a5c257a7bc7d7cce8e71e67297cd848bec197107f3b6614f66b71cd10063874','exact compact extracted archive pin')
    req(receipt['pins']==PINS and receipt['owner']=='2acd9e45765a2ae6b9ccf4e4' and len(receipt['frames'])==36,'actual P89 recorded source packet identity')
    stock=replay_stock(receipt)
    # Confirm actual archive first loss is merge, not missing raw geometry.
    wave1=stock['rows'][:12]
    req(len({r['raw_q_sha'] for r in wave1})==len({r['prepared_q_sha'] for r in wave1})==len({r['writer_q_sha'] for r in wave1})==12,'first wave actual q distinctions')
    for a,b in PAIRS:req(wave1[a]['selected']==wave1[b]['selected'] and wave1[b]['old_cosine']>=.985,'actual reverse-order collision')
    for wave in (2,3):
        q=stock['rows'][(wave-1)*12:wave*12]
        for a,b in PAIRS:req(q[a]['writer_q_sha']==q[b]['writer_q_sha'],'later actual reverse geometry alias')
    # Localize source-order alias vs source-only bag SDR and actual merge.
    order=[]
    for a,b in PAIRS:
        aa,bb=receipt['frames'][a],receipt['frames'][b];x,y=aa['source'],bb['source']
        sa=ReadoutMath.compute_cortical_sdr2048(x['stimulus_ids'],normalize=False)
        sb=ReadoutMath.compute_cortical_sdr2048(y['stimulus_ids'],normalize=False)
        rec=dict(lessons=[a,b],ordered_source_ids_distinct=x['source']['source_span']['source_tokens']!=y['source']['source_span']['source_tokens'],
                 source_bag_equal=sorted(x['source']['source_span']['source_tokens'])==sorted(y['source']['source_span']['source_tokens']),
                 source_only_writer_SDR_equal=torch.equal(sa,sb),writer_q_distinct=x['q']['sha256']!=y['q']['sha256'],
                 actual_stock_merge_preserved_anchor=bb['stock_training_replay']['old_candidate_pole']['sha256']==bb['stock_training_replay']['pole_after']['sha256'],
                 actual_stock_merge_changed_SDR=bb['stock_training_replay']['old_candidate_sdr']['sha256']!=bb['stock_training_replay']['sdr_after']['sha256'])
        req(all(rec[k] for k in ('ordered_source_ids_distinct','source_bag_equal','source_only_writer_SDR_equal','writer_q_distinct','actual_stock_merge_preserved_anchor')),'actual source order/SDR merge localization')
        order.append(rec)
    return dict(receipt_sha256=fsha(path),stock=stock,first_wave_order_collision=order,candidate=candidate(receipt,tok),torch=torch.__version__)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.receipt,a.assets),sort_keys=True,indent=2)+'\n')
