#!/usr/bin/env python3
"""Independent R13 exact source/fit-only/update/path/held-order and gate validation."""
import argparse,collections,gzip,itertools,json
from pathlib import Path
import numpy as np
import confirm_temporal_bridge as confirm
from adverse_transition_stress import strict_assess,counts
from temporal_bridge_benchmark import features,observed_transition
from source_protocol_common import canonical,sha,require

def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();sources={};raws={}
 for f in a.archive.glob('*_sources.json'):
  seed,world=f.stem.split('_',1);world=world.removesuffix('_sources');seed=int(seed);rows=json.loads(f.read_text());sources[seed,world]={r['id']:r for r in rows};raws[seed,world]=rows;require(len(rows)==len(sources[seed,world]),'distinct source bytes')
  for r in rows:require(r['raw']==r['first']+'; '+r['second'] and sha(r['raw'].encode())[:32]==r['id'] and np.array_equal(features(r['first'].encode()),r['x'])and np.array_equal(observed_transition(r['first'].encode(),r['second'].encode()),r['y']),'exact first source/observed next target')
  for l,r in itertools.combinations(('fit','cal','held'),2):
   x,y=([z for z in rows if z['split']==k]for k in (l,r));require(not{z['group']for z in x}&{z['group']for z in y} and not{tuple(z['pattern'])for z in x}&{tuple(z['pattern'])for z in y}and not{z['template']for z in x}&{z['template']for z in y},'source/ref/template/combo split distinct')
 stats=collections.Counter();paths=collections.defaultdict(list);matrices={};gates={};helds={};max_error=0.;dose_totals=collections.defaultdict(float)
 with gzip.open(a.archive/'receipts.jsonl.gz','rt')as f:
  for line in f:
   r=json.loads(line);kind=r['kind'];stats[kind]+=1;key=(r['seed'],r['world'],tuple(r['order']));lookup=sources[key[:2]]
   if kind=='write':
    s,t=lookup[r['source']],lookup[r['target_source']];require(s['split']==t['split']=='fit'and s['domain']==t['domain']==r['order'][r['phase']]and (s['id']!=t['id'])==(r['mode']=='deranged'),'FIT only, exact deranged source control');error=abs(r['dose']-.02);require(error<2e-9,'actual represented operator update dose');max_error=max(max_error,error);dose_totals[key+(r['mode'],)]+=r['dose']
   if kind=='structure':
    require(abs(r['dose']+r['radial_dose']-r['matched_total'])<2e-12,'actual structural total path');paths[key+(r['phase'],r['epoch'])].append(r['matched_total']);dose_totals[key+(r['mode'],)]+=r['dose']+r['radial_dose']
   if kind=='panel':
    require(all(x['split']!='held'for x in r['predictions'])and {x['id']for x in r['predictions']}=={x['id']for x in lookup.values()if x['split']!='held'},'no held panel before gate');require(r['parameter_count']==r['inference_multiply_count']==80,'matched budget');matrices[key+(r['mode'],r['phase'])]=np.array(r['operator'])
   if kind=='gate':
    require(key not in gates,'unique prospective CAL gate');gates[key]=r
    cal=[x for x in raws[key[:2]]if x['split']=='cal'];fit=[x for x in raws[key[:2]]if x['split']=='fit'];by=collections.defaultdict(set)
    for x in fit:by[x['first']].add(tuple(x['y']))
    conflict=sum(len(v)>1 for v in by.values())/len(by);require(abs(conflict-r['conflict_fraction'])<1e-14,'literal input conflict gate');
    if r.get('reason')=='dose_or_structure_refusal':require(not r['qualified'],'dose abstain');continue
    pred={(m,ph):strict_assess(matrices[key+(m,ph)],cal)for m in confirm.MODES for ph in (0,1)};final={m:counts(pred[m,1])for m in confirm.MODES};require(final==r['cal'],'independent strict CAL metrics');ad=final['adaptive'];joint=sum(v['joint']for v in ad.values())/len(cal);other=max(sum(v['joint']for v in final[m].values())/len(cal)for m in confirm.MODES if m!='adaptive');old={x['id']:x for x in pred['adaptive',0]if x['domain']==r['order'][0]};aft={x['id']:x for x in pred['adaptive',1]if x['domain']==r['order'][0]};oldok=sum(x['joint']for x in old.values());ret=sum(x['joint']and aft[k]['joint']for k,x in old.items());gg=collections.defaultdict(list)
    for x in pred['adaptive',1]:gg[(x['domain'],x['group'])].append(x)
    gr={f'{d}-{g}':sum(x['joint']for x in z)/len(z)for(d,g),z in gg.items()};qual=conflict<=.10 and all(v['joint']/v['n']>=.8 for v in ad.values())and oldok>0 and ret/oldok>=.9 and joint-other>=.1 and min(gr.values())>=.8;require(qual==r['qualified'] and gr==r['cal_group_rates']and oldok==r['old_cal_correct'] and ret==r['old_cal_retained'],'predeclared strict CAL decision')
   if kind=='held_after_gate':
    require(key in gates and key not in helds and gates[key]['qualified']==r['qualified'],'held evaluation only after frozen gate');held=[x for x in raws[key[:2]]if x['split']=='held'];hp={m:strict_assess(matrices[key+(m,1)],held)for m in confirm.MODES};require(hp==r['predictions']and {m:counts(v)for m,v in hp.items()}==r['held'],'exact frozen HELD predictions/metric');helds[key]=r
 for z in paths.values():require(len(z)==5 and max(z)==min(z),'all five controls exact structural path')
 require(len(gates)==24 and len(helds)==24,'complete24 worlds/orders');errs=[];mx=0.
 for key in gates:
  doses=[dose_totals[key+(m,)]for m in confirm.MODES];mx=max(mx,max(doses)-min(doses));require(max(doses)-min(doses)<1e-8,'same total represented operator path budget')
  r=gates[key];v=helds[key];a0=v['held']['adaptive'];joint=sum(x['joint']for x in a0.values())/sum(x['n']for x in a0.values());performance=all(x['joint']/x['n']>=.8 for x in a0.values());errs.append(dict(seed=key[0],world=key[1],order=key[2],accepted=r['qualified'],held_joint=joint,held_performance_pass=performance,authority_pass=r['conflict_fraction']<=.10,false_accept_accuracy=bool(r['qualified']and not performance),false_reject_accuracy=bool(not r['qualified']and performance),false_reject_authority_and_accuracy=bool(not r['qualified']and performance and r['conflict_fraction']<=.1)))
 out=dict(stats=dict(stats),max_update_dose_abs_error=max_error,max_total_path_difference=mx,matched_structural_boundaries=len(paths),false_accept_accuracy=sum(x['false_accept_accuracy']for x in errs),false_reject_accuracy=sum(x['false_reject_accuracy']for x in errs),false_reject_authority_and_accuracy=sum(x['false_reject_authority_and_accuracy']for x in errs),decisions=errs);a.out.write_text(canonical(out)+'\n');print(canonical({k:v for k,v in out.items()if k!='decisions'}))
if __name__=='__main__':main()
