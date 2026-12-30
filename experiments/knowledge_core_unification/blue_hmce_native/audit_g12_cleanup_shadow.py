#!/usr/bin/env python3
"""Supplemental G12 actual second-facet cleanup localization.

Exact actual physical pole bank before/after each native writer. For positive
primary cleanup, detached direct .985 merge threshold of actual precleanup q
against same observed writer-time bank; no sequential counterfactual, no
external token routing. Report actual chosen counterpart and cue collapse.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,req,unpack
from audit_phase_admission import digest_bank,unit,dist,T

def run(path):
    groups={};prep={};done=set();terms=set();rows=0;terminal=None
    for r in iter_receipts(path):
        rows+=1;s=r['stage'];g=(r.get('order'),r.get('arm'));k=(*g,r.get('wave'),r.get('lesson'))
        if s=='arm_start':groups[g]=dict(bank=np.empty((0,64),np.float32),first_rows=collections.defaultdict(set),first_last={},second=[],all_writes=0)
        elif s=='train_query'and g in groups:prep[k]=r
        elif s=='ca3_write'and g in groups:
            o=groups[g];a=o['bank'];i=r['selected'];n=r['n_before'];new=r['n_after']-n;t=prep.pop(k);req(t['key']==r['key']and digest_bank(a)==r['bank_before']and len(a)==n,'exact native source/physical bank')
            q=unpack(r['q']);req(np.max(np.abs(q-unit(unpack(t['q']))))<2e-7,'real selected prep/native writer join')
            o['all_writes']+=1;phase=r['key'].split('-',2)[1];suffix=r['key'].split('-',2)[2];cl=[x for x in t['events']if x['stage']=='ca3_cleanup'];primary=cl[0]if len(cl)==1 and cl[0]['candidates']and cl[0]['candidates'][0]['score']>=.25 and cl[0]['top_index']>=0 else None
            if phase==g[0][0]:o['first_rows'][i].add(suffix);o['first_last'][suffix]=(i,q.copy())
            else:
                prior=o['first_last'].get(suffix);req(prior is not None,'matched prior source question facet')
                raw=unit(unpack(primary['q']))if primary else None
                score=float(np.max(a.astype(np.float64)@raw))if raw is not None and len(a)else None
                wscore=float(np.max(a.astype(np.float64)@q))if len(a)else None
                old=r['old_candidate'];v=a[old]if old is not None else None
                o['second'].append(dict(wave=r['wave'],lesson=r['lesson'],source=r['key'],actual_row=i,new=bool(new),same_counterpart_row=i==prior[0],on_first_phase_row=i in o['first_rows'],positive_primary=primary is not None,raw_max_actual_writer_bank=score,writer_max_actual_writer_bank=wscore,raw_would_append=bool(score is not None and score<T),writer_exact_old=bool(v is not None and np.array_equal(q,v)),precleanup_to_actual_old=dist(raw,v)if raw is not None and v is not None else None,writer_to_actual_old=dist(q,v)if v is not None else None,actual_primary_row=primary['top_index']if primary else None,actual_writer_sha=r['q']['sha256']))
            pole=unpack(r['pole_after']).astype(np.float32)
            if new:a=np.concatenate((a,pole.reshape(1,64)),axis=0);o['bank']=a
            else:a[i]=pole
            req(digest_bank(a)==r['bank_after'],'exact reconstructed full native bank after each writer')
        elif s=='arm_terminal'and g in groups:terms.add(g)
        elif s=='arm_restored'and g in groups:done.add(g)
        elif s=='terminal':terminal=r
    out={}
    for g,o in groups.items():
        if g not in done or g not in terms:continue
        ss=o['second'];pos=[x for x in ss if x['positive_primary']]
        med=lambda k:float(np.median([x[k]for x in pos if x[k]is not None]))if any(x[k]is not None for x in pos)else None
        out['/'.join(g)]=dict(all_actual_writes=o['all_writes'],first_rows=len(o['first_rows']),final_rows=len(o['bank']),second_writes=len(ss),second_new_actual=sum(x['new']for x in ss),second_on_first_phase_row=sum(x['on_first_phase_row']for x in ss),second_same_counterpart_row=sum(x['same_counterpart_row']for x in ss),second_writer_exact_old=sum(x['writer_exact_old']for x in ss),positive_primary=len(pos),raw_would_append_but_actual_merges=sum(x['raw_would_append']and not x['new']for x in pos),raw_would_append_and_actual_appends=sum(x['raw_would_append']and x['new']for x in pos),actual_appends_despite_raw_not_distinct=sum(not x['raw_would_append']and x['new']for x in pos),median_raw_to_actual_nearest=med('precleanup_to_actual_old'),median_writer_to_actual_nearest=med('writer_to_actual_old'),rows=ss)
    return dict(scope='exploratory detached exact observed actual writer-time bank, source phase chronology; complete restored arms only, no counterfactual sequential allocation or efficacy',rows_read=rows,status=None if terminal is None else terminal['status'],arms=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:{x:y for x,y in v.items()if x!='rows'}for k,v in d['arms'].items()})
if __name__=='__main__':main()
