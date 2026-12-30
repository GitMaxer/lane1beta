#!/usr/bin/env python3
"""Independent exact prefix audit after externally interrupted native owner.

The immutable prospective auditor still demands actual terminal. Reuse its
entire event-by-event validation, and extract the *verified prefix* only from
its specific expected `actual terminal` refusal. Never synthesize a terminal,
restore, matched route, or unobserved trial. Three completed arms and the
unfinished sham are reported with different denominators.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import audit_g12_conflict_fork as full
from audit_native_v3 import iter_receipts,req
from audit_g12_full_dose import DOSE_FIELDS,summary,pair,paired_sources

FROZEN_AUDITOR='84627ce833e08c35d45913214fdc46da85e2f000232d76257324de95589ade50'

def verified_prefix(path):
    req(hashlib.sha256(Path(full.__file__).read_bytes()).hexdigest()==FROZEN_AUDITOR,'exact frozen original audit source')
    try:full.run(path)
    except RuntimeError as err:
        req(str(err)=='actual terminal','original audit encountered only expected missing real terminal')
        tb=err.__traceback__
        while tb and tb.tb_frame.f_code is not full.run.__code__:tb=tb.tb_next
        req(tb is not None,'actual original validated prefix state')
        state=tb.tb_frame.f_locals.copy()
        req(state['start']is not None and state['terminal']is None,'strictly incomplete native run')
        return state
    raise RuntimeError('not an interrupted run; use original terminal audit')

def run(path):
    s=verified_prefix(path);start=s['start'];cp=s['checkpoint'];banks=s['banks'];panels=s['panels'];parity=s['parity'];terms=s['terms'];restored=s['restored'];dose=s['dose'];writer=s['writer'];frames=s['frames'];train=s['train'];cases=s['cases']
    protocol=json.loads(Path(__file__).with_name('G12_CONFLICT_PROTOCOL.json').read_text());req(start['seed']==protocol['seed']and start['policies']==protocol['policies']and {k:x['raw_sha']for k,x in cases.items()}==protocol['source_raw_sha'],'exact frozen exposed corpus and roster')
    req(all(r['lessons']==protocol['lesson_source_order'][str(w)]for (arm,w),r in train.items()),'actual frozen chronology of completed native waves')
    completed=['stock','precleanup_only','conflict_true'];req(set(terms)==set(restored)==set(completed)and set(parity)==set(completed+['conflict_sham']),'only three completed restored arms, sham parity only')
    base=panels[('stock_A','post-first')];prior=[k for k,x in base.items()if x['compact']['exact']is True];req(prior==cp['prior_exact_sources']and len(prior)>0 and not cp['strict_first_acquired'],'actual shared stock acquired pool, strict gate failed')
    oldBank=len(s['frozen_bank'].rows);writes=collections.Counter();old_writes=collections.Counter();new_writes=collections.Counter();refusals=collections.defaultdict(collections.Counter);stages=collections.Counter();last=None;free=[]
    for r in iter_receipts(path):
        last=r;a=r.get('arm');z=r['stage'];stages[a,z]+=1
        if z=='ca3_write':
            writes[a]+=1;old_writes[a]+=r['selected']<oldBank;new_writes[a]+=r['n_after']>r['n_before']
        if z=='conflict_refusal':refusals[a][(r.get('wave'),r['reason'])]+=1
        if z=='panel':free.append(r)
    req(sum(writes.values())==s['actual_writes'] and last['stage']!='terminal','exact witnessed prefix subtotal')
    req(stages['conflict_sham','arm_terminal']==stages['conflict_sham','arm_restored']==0 and not panels[('conflict_sham','retention-first')] and not panels[('conflict_sham','post-second')],'no unobserved sham outcome/restore')
    out={};complete_doses={}
    for (a,w),r in sorted(dose.items()):
        wr=writer[a,w];req(len(wr)==2*r['lessons']and frames[a,w]==r['physical_ticks']==10*r['lessons']and sum(x['scored']for x in wr)==r['scored'],'exact actual completed native dose')
        for dest,src in DOSE_FIELDS.items():req(abs(r[dest]-sum(float(x[src])for x in wr))<1e-10*max(1.,abs(r[dest])),'actual summed W/aux dose '+dest)
        complete_doses.setdefault(a,[]).append(dict(wave=w,lessons=r['lessons'],physical_ticks=r['physical_ticks'],scored=r['scored'],eventless=r['eventless'],**{z:r[z]for z in DOSE_FIELDS}))
    for a in completed+['conflict_sham']:
        req(set(panels[a,'fork-prior-parity'])==set(prior)and all(panels[a,'fork-prior-parity'][k]['native_sha']==base[k]['native_sha']and panels[a,'fork-prior-parity'][k]['compact']['exact']is True for k in prior),'exact actual acquired source prior parity')
        val=dict(status='COMPLETE_AND_RESTORED'if a in completed else'INTERRUPTED_NO_OUTCOME_OR_RESTORE',actual_completed_waves=complete_doses[a],completed_native_writes=writes[a],writes_into_initial_A_rows=old_writes[a],actual_new_rows=new_writes[a],actual_admissions=len(s['admitted'][a]),actual_corrections=len(s['corrected'][a]),actual_training_writer_corrections=sum(len(v)for (aa,w),v in s['writer_correction'].items()if aa==a),actual_free_corrections=len(s['free_corrections'][a]),verified_families=len(banks[a].verified),actual_bank_rows=len(banks[a].rows),remaining_pending_lesson_or_batch={'selected_train_queries':stages[a,'train_query'],'physical_frames':sum(n for (aa,w),n in frames.items()if aa==a),'teacher_position_receipts':sum(len(v)for (aa,w),v in writer.items()if aa==a),'scored_teacher_positions':sum(sum(x['scored']for x in v)for (aa,w),v in writer.items()if aa==a)},conflict_refusal=[dict(wave=w,reason=z,count=n)for (w,z),n in sorted(refusals[a].items(),key=lambda z:(z[0][0]or 0,z[0][1]))])
        if a in completed:
            req(len(complete_doses[a])==3 and writes[a]==96,'complete native B branch')
            old={k:x['compact']for k,x in panels[a,'retention-first'].items()};new={k:x['compact']for k,x in panels[a,'post-second'].items()};req(len(old)==len(new)==36 and set(prior)<=set(old),'exact full post-B native panel')
            ret=sum(old[k]['exact']is True for k in prior);req(ret==terms[a]['old_answers']['retained']and terms[a]['old_answers']['prior_exact']==len(prior),'actual specific conditional prior retention')
            pairs=[]
            for k,x in old.items():
                k2=k.replace('g12-A-','g12-B-',1);req(k2 in new,'matched facet source counterpart');pairs.append(pair(x,new[k2]))
            val.update(prior_retained=ret,prior_exact=len(prior),old_specific=[dict(source=k,before=base[k]['compact']['ids'],after=old[k]['ids'],exact=old[k]['exact'],eventful=old[k]['first_eventful'],actual_before_after_geometry=pair(base[k]['compact'],old[k]))for k in prior],A_summary=summary(list(old.values())),B_summary=summary(list(new.values())),B_by_category={c:summary([x for x in new.values()if x['category']==c])for c in sorted({x['category']for x in new.values()})},B_role_pairs=paired_sources(new),facet_pairs=dict(n=len(pairs),**{z:sum(x[z]for x in pairs)for z in ('same_selected_q','same_selected_row','same_first_read','same_first_score','both_eventful','both_exact')},pairs=pairs))
        else:val.update(prior_retained=None,B_summary=None,matched_route_control_qualified=False)
        out[a]=val
    req(s['local_replays']==s['global_replays']==len(s['corrected']['conflict_true'])and not s['corrected']['conflict_sham'],'all actual local/global corrections replayed; no valid matched sham invocation')
    count_frames=sum(frames.values());count_writer=sum(len(x)for x in writer.values());req(count_frames==sum(n for (a,z),n in stages.items()if z=='hmce_train_physical')and count_writer==sum(n for (a,z),n in stages.items()if z=='writer'),'actual physical and writer prefix counts')
    return dict(scope='externally interrupted exact native prefix; original frozen audit passed every witnessed event and refused absent terminal; no completed sham or efficacy',status='PARTIAL_NO_NATIVE_TERMINAL',seed=start['seed'],strict_A=cp['strict_first_acquired'],common_prior=len(prior),acquired_owner=cp['owner'],acquired_W=cp['W'],acquired_rng=cp['rng_sha'],actual_original_prefix_events=s['records'],actual_completed_CA3_writes=sum(writes.values()),actual_train_physical_frames=count_frames,actual_teacher_position_receipts=count_writer,actual_scored_teacher_position_receipts=sum(sum(x['scored']for x in v)for v in writer.values()),actual_free_reads=len(free),actual_free_ticks=sum(r['actual']['physical_ticks']for r in free),actual_global_replays=s['global_replays'],actual_local_replays=s['local_replays'],completed_stock_A_dose=complete_doses['stock_A'],arms=out,last_observed_stage=last['stage'],last_observed_arm=last.get('arm'),last_observed_wave=last.get('wave'),last_observed_tick=last.get('before'))

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v if k!='arms'else {a:{z:x for z,x in r.items()if z not in('old_specific','B_role_pairs','facet_pairs')}for a,r in v.items()}for k,v in d.items()})
if __name__=='__main__':main()
