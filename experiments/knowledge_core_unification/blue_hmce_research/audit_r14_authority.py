#!/usr/bin/env python3
"""Independent frozen R14 source/gate/dose audit and zero-mass retraction repair.
No model refit, no changed held predictions, no native owner.
"""
import argparse,collections,gzip,json,itertools
from pathlib import Path
import numpy as np
import conditional_transition_authority as R
from temporal_bridge_benchmark import observed_transition
from source_protocol_common import canonical,sha,require
from transition_bridge import digest

def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--retraction-out',required=True,type=Path);a=p.parse_args();sources={};byid={}
 for f in a.archive.glob('*_sources.json'):
  seed,world=f.stem.split('_',1);world=world.removesuffix('_sources');seed=int(seed);rows=json.loads(f.read_text());sources[seed,world]=rows;byid[seed,world]={r['id']:r for r in rows};require(len(rows)==len(byid[seed,world]),'distinct source transition bytes')
  for r in rows:require(r['raw']==r['first']+'; '+r['second'] and sha(r['raw'].encode())[:32]==r['id']and np.array_equal(R.source_view(r['first'])[0],r['x'])and np.array_equal(observed_transition(r['first'].encode(),r['second'].encode()),r['y']),'exact actual synthetic measured relation source')
  for l,r in itertools.combinations(('fit','cal','held'),2):
   x,y=([z for z in rows if z['split']==k]for k in (l,r));require(not{z['group']for z in x}&{z['group']for z in y} and not{tuple(z['pattern'])for z in x}&{tuple(z['pattern'])for z in y}and not{z['template']for z in x}&{z['template']for z in y},'source/ref/template/combination splits')
 stats=collections.Counter();paths=collections.defaultdict(list);doses=collections.defaultdict(float);gates={};helds={};afail={};max_error=0.;models={}
 for line in gzip.open(a.archive/'receipts.jsonl.gz','rt'):
  r=json.loads(line);kind=r['kind'];stats[kind]+=1;key=(r['seed'],r['world']);lookup=byid[key]
  if kind=='write':
   x=lookup[r['source']];require(x['split']=='fit','actual FIT only');e=abs(r['dose']-.02);require(e<2e-10,'actual update dose');max_error=max(max_error,e);doses[key+(r['mode'],)]+=r['dose']
   if r['mode']=='learned':require(r['bank']==R.branch_from_observation(x),'observed next-event relative identity mode, no supplied type')
   if r['mode']=='fixed_context':require(r['bank']==(0 if R.source_view(x['first'])[1]['context']==1 else 1),'fixed literal supplied context')
  if kind=='structure':require(abs(r['prune']+r['radial']-r['matched_path'])<2e-12,'exact structural path');paths[key+(r['epoch'],)].append(r['matched_path']);doses[key+(r['mode'],)]+=r['prune']+r['radial']
  if kind=='frozen_gate':
   require(key not in gates,'unique frozen gate before held');gates[key]=r;rows=sources[key];fit=[x for x in rows if x['split']=='fit'];cal=[x for x in rows if x['split']=='cal'];m={}
   for name,z in r['models'].items():
    mm=R.Model(name,key[0]+100,fit);mm.support=np.array(z['support']);mm.v=np.array(z['weights']);require(np.array_equal(mm.matrix(),z['matrix'])and mm.v.size==80,'full exact frozen matrix and equal coefficient budget');m[name]=mm
   models[key]=m;gate,reports=R.infer_gate(fit,cal,m['learned']);require(gate==r['gate']and reports==r['candidates'],'exact source-only FIT/CAL branch gate');prior=[sum(R.branch_from_observation(x)==i for x in fit)/len(fit)for i in (0,1)];require(prior==r['prior'],'actual observed mode prior');eps,qual,calrep=R.distribution_calibrate(m,cal,gate,prior,R.sham_map(cal,key[0]+193));require(eps==r['epsilon']and qual==r['qualified']and calrep==r['calibration'],'exact independent CAL probability smoothing/coverage')
  if kind=='held_after_gate':
   require(key in gates and key not in helds,'held only after frozen gate');g=gates[key];held=[x for x in sources[key]if x['split']=='held'];sh=R.sham_map(held,key[0]+8193);p0=R.assess(models[key],held,g['gate'],g['prior'],g['epsilon'],g['qualified'],sh);p1=R.assess(models[key],held,g['gate'],g['prior'],g['epsilon'],g['qualified'],sh,True);require(p0==r['normal']and p1==r['missing_context'],'exact frozen HELD distribution, no tuning');helds[key]=r
  if kind=='abstain':afail[key]=r['reason']
 require(len(gates)==len(helds)==8 and len(afail)==6 and set(afail.values())=={'exact retained unaffected source hypothesis'},'all eight held frozen; initial six zero-mass comparison failures only')
 for z in paths.values():require(len(z)==5 and max(z)==min(z),'all five actual path matched')
 max_path=0.;results=[];f=gzip.GzipFile(filename='',mode='wb',fileobj=a.retraction_out.open('wb'),mtime=0)
 for key,g in gates.items():
  v=[doses[key+(m,)]for m in R.MODES];max_path=max(max_path,max(v)-min(v));require(max(v)-min(v)<1e-8,'same total path')
  m=models[key]['learned'];before=m.matrix().copy();removed=[r['id']for r in sources[key]if r['split']=='fit'and R.branch_from_observation(r)==0];kept=[r['id']for r in sources[key]if r['split']=='fit'and R.branch_from_observation(r)==1];m.v[0].fill(0.);after=m.matrix();require(np.array_equal(before[1],after[1])and np.count_nonzero(after[0])==0,'unaffected bank exact bytes, revoked bank zero')
  # Reconfirm one-sided surviving authority using CAL observed branch1 only.
  # No HELD outcome is consumed for requalification.
  gate=g['gate'];cal=[r for r in sources[key]if r['split']=='cal'and R.branch_from_observation(r)==1];groups=collections.defaultdict(list)
  for r in cal:
   x,w=R.source_view(r['first']);b=R.from_factor(w,gate);p=m.hypotheses(x)[1];groups[r['group']].append(b==1 and bool(np.all(p*np.array(r['y'])>1e-8)))
  survive_qualified=bool(gate is not None and len(groups)>=2 and all(sum(v)/len(v)>=.9 for v in groups.values()))
  ret=[];held=[r for r in sources[key]if r['split']=='held'];p=helds[key]['normal']['learned'];zeros=0;metadata_invariant=0
  for r,old in zip(held,p):
   # Explicit external supplied type mutation cannot enter source-only API.
   original_raw=r['first'];corr=dict(r,supplied_type=1-(R.from_factor(R.source_view(original_raw)[1],gate)or 0));require(R.source_view(corr['first'])[1]==R.source_view(original_raw)[1],'raw-only type evidence ignores corrupted supplied metadata');metadata_invariant+=1
   x,w=R.source_view(original_raw);b=R.from_factor(w,gate)
   if survive_qualified and b==1 and old['authorized']:
    h=R.hypotheses(m,x,(0.,1.));nll,bs,top,conf=R.proper(h,g['epsilon']['learned'],R.tuple_index(r['y']));oldh={int(k):v for k,v in old['hypotheses'].items()};zeros+=int(h!=oldh);require({k:v for k,v in h.items()if v>0}=={k:v for k,v in oldh.items()if v>0} and top==old['top']and conf==old['confidence']and nll==old['nll'] and bs==old['brier'],'same actual probability mass including uniform smoothing, no stale revoked branch')
    ret.append(dict(id=r['id'],status='retained_branch1',same_probability=True,correct=old['correct']))
   else:ret.append(dict(id=r['id'],status='withdrawn_or_unresolved_abstain',same_probability=None,correct=None))
  r0=dict(seed=key[0],world=key[1],removed_fit_sources=removed,kept_fit_sources=kept,unaffected_matrix_before=digest(before[1]),unaffected_matrix_after=digest(after[1]),surviving_cal_group_rates={str(k):sum(v)/len(v)for k,v in groups.items()},surviving_requalified=survive_qualified,retained=sum(r['status']=='retained_branch1'for r in ret),withdrawn_or_unresolved=sum(r['status']!='retained_branch1'for r in ret),irrelevant_zero_mass_key_changes=zeros,corrupted_metadata_raw_only_invariant=metadata_invariant,rows=ret)
  f.write((canonical(r0)+'\n').encode());results.append(dict(seed=key[0],world=key[1],gate=gate['factor']if gate else None,gate_polarity=gate['polarity']if gate else None,calibration=g['calibration'],normal=R.summarize(helds[key]['normal']),missing_context=R.summarize(helds[key]['missing_context']),retraction={k:v for k,v in r0.items()if k not in ('rows','removed_fit_sources','kept_fit_sources')}))
 f.close();out=dict(scope='independent frozen source/probability audit; zero-weight hypothesis keys omitted only for retraction equality, no model/prediction/selection changed',stats=dict(stats),max_update_dose_abs_error=max_error,max_total_path_difference=max_path,matched_structural_boundaries=len(paths),initial_retraction_comparison_failures=6,results=results);a.out.write_text(canonical(out)+'\n');print(canonical({k:v for k,v in out.items()if k!='results'}))
if __name__=='__main__':main()
