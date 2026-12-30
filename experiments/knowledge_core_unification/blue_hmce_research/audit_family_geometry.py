#!/usr/bin/env python3
"""Independent R15 frozen CAL family identity and held risk/retention/dose audit."""
import argparse,collections,gzip,itertools,json
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from temporal_bridge_benchmark import observed_transition
from source_protocol_common import canonical,sha,require

def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();sources={};byid={}
 for f in a.archive.glob('*_sources.json'):
  seed,world=f.stem.split('_',1);world=world.removesuffix('_sources');seed=int(seed);rows=json.loads(f.read_text());sources[seed,world]=rows;byid[seed,world]={r['id']:r for r in rows};require(len(rows)==len(byid[seed,world]),'distinct source bytes')
  for r in rows:require(r['raw']==r['first']+'; '+r['second'] and sha(r['raw'].encode())[:32]==r['id']and np.array_equal(R.lib(r['first'])[0],r['library'])and np.array_equal(observed_transition(r['first'].encode(),r['second'].encode()),r['y']),'exact source observed feature/next tuple')
  for l,r in itertools.combinations(('fit','cal','held'),2):
   x,y=([z for z in rows if z['split']==k]for k in (l,r));require(not{z['group']for z in x}&{z['group']for z in y} and not{tuple(z['pattern'])for z in x}&{tuple(z['pattern'])for z in y}and not{z['template']for z in x}&{z['template']for z in y},'source/ref/template split')
 c=collections.Counter();paths=collections.defaultdict(list);doses=collections.defaultdict(float);calrecords={};matrices={};chosen={};helds={};abstains={};max_error=0.;search_writes=collections.Counter();results=[]
 for line in gzip.open(a.archive/'receipts.jsonl.gz','rt'):
  r=json.loads(line);kind=r['kind'];c[kind]+=1;key=(r['seed'],r['world'],tuple(r['order']));lookup=byid[key[:2]]
  if kind=='write':
   s,t=lookup[r['source']],lookup[r['target_source']];require(s['split']==t['split']=='fit'and s['domain']==t['domain']==r['order'][r['phase']]and (s['id']!=t['id'])==(r['mode']=='deranged_poly'),'actual FIT only source/observed target');e=abs(r['dose']-.02);require(e<2e-9,'actual matched update');max_error=max(max_error,e);doses[key+(r['mode'],)]+=r['dose'];search_writes[r['mode']]+=1
  if kind=='structure':require(abs(r['prune']+r['radial']-r['matched_path'])<2e-12,'actual structural path');paths[key+(r['phase'],r['epoch'])].append(r['matched_path']);doses[key+(r['mode'],)]+=r['prune']+r['radial']
  if kind=='cal_family':
   ph=r['phase'];m=r['mode'];idx=key+(ph,m);mat=np.array(r['matrix']);matrices[idx]=mat;require(r['parameters']==r['weight_mac']==80 and r['feature_multiplies']==176,'same deployed coefficient/inference budget');rows=[x for x in sources[key[:2]]if x['split']=='cal'and x['domain']in r['order'][:ph+1]];fit=[x for x in sources[key[:2]]if x['split']=='fit'];by=collections.defaultdict(set)
   for x in fit:by[x['first']].add(tuple(x['y']))
   quality=sum(len(v)>1 for v in by.values())/len(by)<=.1;local=collections.defaultdict(set)
   for x in fit:
    if x['domain']in r['order'][:ph+1]:local[x['first']].add(tuple(x['y']))
   require(quality==(sum(len(v)>1 for v in local.values())/len(local)<=.1),'phase-local observed source quality equivalent to complete FIT veto');q=R.observe(mat,rows);qm=R.observe(mat,rows,True);t,g=R.threshold(q,quality);tm,gm=R.threshold(qm,quality);marked=R.mark(q,t);old=None
   if ph==1 and chosen[key+(0,)]['selected']is not None:
    old=R.retention(calrecords[key+(0,chosen[key+(0,)]['selected'])]['cal'],marked,r['order'][0]);g['retention_pass']=bool(old['old_correct']>0 and old['retained']/old['old_correct']>=.9)
   eligible=m in R.DEPLOY and g['qualified']and (old is None or g['retention_pass']);require(g==r['gate']and gm==r['missing_gate']and marked==r['cal']and R.mark(qm,tm)==r['missing_cal']and old==r['retention_against_selected_A']and eligible==r['eligible'],'exact frozen CAL source risk/old retention eligibility');calrecords[idx]=r
  if kind=='controller_gate':
   ph=r['phase'];require(key+(ph,)not in chosen,'unique source-cal family selection');cands=[]
   for m in R.DEPLOY:
    z=calrecords[key+(ph,m)]
    if z['eligible']:
     q=z['gate']['selected'];cands.append((q['correct'],q['authorized'],q['min_group_accuracy'],-R.DEPLOY.index(m),m))
   sel=max(cands)[-1]if cands else None;require(sel==r['selected']and [list(x)for x in cands]==r['candidates'],'exact deterministic controller selection only CAL');chosen[key+(ph,)]=r
  if kind=='held_after_gates':
   require(key+(0,)in chosen and key+(1,)in chosen and key not in helds,'held only after both frozen CAL gates');held=[x for x in sources[key[:2]]if x['split']=='held'];predout={};summ={};fixed=chosen[key+(0,)]['selected'];choices=[fixed,chosen[key+(1,)]['selected']]
   require(choices==r['choices'],'held no model selection')
   for ph in (0,1):
    hr=[x for x in held if x['domain']in r['order'][:ph+1]];predout[ph]={}
    for m in (*R.FAMILIES,'controller','frozen_family_controller'):
     k=choices[ph]if m=='controller'else fixed if m=='frozen_family_controller'else m
     if k is None:pr=[dict(id=x['id'],domain=x['domain'],group=x['group'],correct=False,confidence=-1,prediction=None,authorized=False)for x in hr];pm=pr.copy()
     else:
      z=calrecords[key+(ph,k)];t=z['gate']['selected']['threshold']if z['gate'].get('selected')else None;tm=z['missing_gate']['selected']['threshold']if z['missing_gate'].get('selected')else None
      if m in ('controller','frozen_family_controller')and not z['eligible']:t=None;tm=None
      pr=R.mark(R.observe(matrices[key+(ph,k)],hr),t);pm=R.mark(R.observe(matrices[key+(ph,k)],hr,True),tm)
     require([pr,pm]==r['predictions'][str(ph)][m],'exact frozen held predictions');predout[ph][m]=(pr,pm);summ[f'{ph}-{m}']=dict(normal=R.summarize(pr),missing=R.summarize(pm),selected=k)
     if ph==1:summ[f'{ph}-{m}']['old_retention']=R.retention(predout[0][m][0],pr,r['order'][0])
   require(summ==r['summary'],'exact independent held metrics');helds[key]=r
   # Also raw old joint retention regardless of confidence; no recomputation of models.
   rr={}
   for m in (*R.FAMILIES,'controller','frozen_family_controller'):
    b={x['id']:x for x in predout[0][m][0]if x['domain']==r['order'][0]and x['correct']};af={x['id']:x for x in predout[1][m][0]};rr[m]=dict(old_raw_correct=len(b),raw_retained=sum(af[i]['correct']for i in b),raw_lost=[i for i in b if not af[i]['correct']])
   results.append(dict(seed=key[0],world=key[1],order=key[2],choices=choices,summary=summ,raw_old_retention=rr))
  if kind=='abstain':abstains[key]=r['reason']
 for vals in paths.values():require(len(vals)==10 and max(vals)==min(vals),'all ten actual epoch paths matched')
 mx=0.
 for key in helds:
  z=[doses[key+(m,)]for m in R.FAMILIES];mx=max(mx,max(z)-min(z));require(max(z)-min(z)<1e-8,'same complete actual path budget')
 out=dict(stats=dict(c),max_update_dose_abs_error=max_error,max_total_path_difference=mx,matched_structural_boundaries=len(paths),actual_writes_by_family=dict(search_writes),model_family_search_writer_count=sum(v for k,v in search_writes.items()if k in R.DEPLOY),no_ensemble=True,abstentions=[dict(seed=k[0],world=k[1],order=k[2],reason=v)for k,v in abstains.items()],results=results);a.out.write_text(canonical(out)+'\n');print(canonical({k:v for k,v in out.items()if k!='results'}))
if __name__=='__main__':main()
