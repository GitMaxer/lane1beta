#!/usr/bin/env python3
"""Read-only independent G13d actual geometry; distinct from broad route gate audit."""
import argparse,base64,collections,hashlib,itertools,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'P11'))
from audit_v14_stock import tensor,tensor_native_sha,req,sha,canon
def arr(r):return np.frombuffer(tensor(r),dtype=np.dtype(r['dtype']).newbyteorder('<')).reshape(r['shape']).astype(np.float64)
def cosine(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b);return float(np.dot(a,b)/den) if den else None
def jaccard(a,b):
 a=a!=0;b=b!=0;den=np.count_nonzero(a|b);return float(np.count_nonzero(a&b)/den) if den else None
def overlap(a,b):
 a=a!=0;b=b!=0;n=int(np.count_nonzero(a&b));ka=int(np.count_nonzero(a));kb=int(np.count_nonzero(b));e=ka*kb/a.size;den=min(ka,kb)-e
 return n,None if den<=0 else float((n-e)/den)
def stat(xs):
 return None if not xs else dict(n=len(xs),median=float(np.median(xs)),mean=float(np.mean(xs)),min=float(min(xs)),max=float(max(xs)))
def audit(raw):
 h=hashlib.sha256();start=None;terminal=None;restores={};obs=collections.defaultdict(dict);writes=collections.defaultdict(list);memory={};route=collections.defaultdict(dict);read_terminal={};n=0;partial=0;reads=collections.defaultdict(dict)
 for line in raw.open('rb'):
  try:r=json.loads(line)
  except json.JSONDecodeError:partial=len(line);break
  h.update(line);n+=1;s=r['stage'];m=r.get('mode')
  if s=='start':start=r
  elif s=='event_observation':req(r['source']not in obs[m],'unique actual source observation');obs[m][r['source']]=r
  elif s=='event_admission_write':writes[m].append(r)
  elif s=='memory_admission_terminal':memory[m]=r
  elif s=='mode_restored':restores[m]=r
  elif s=='panel' and r['arm']==r['filter_mode']:
   m=r['arm'];k=r['key'];req(k not in route[m],'unique actual free same-source panel');rank=r['ranks'][0];rec=r['receipts'][0];event=rank['eventful'];req(type(event)is bool and event==rec['eventful'],'actual first native event availability');route[m][k]=dict(qualified=r['qualified_route'],typed=bool((r['ledger_route']or{}).get('typed_source_evidence')),reason=(r['ledger_route']or{}).get('reason'),eventful=event)
   sc=base64.b64decode(rank['score_f32_b64'],validate=True);a=np.frombuffer(sc,dtype='<f4');req(a.shape==(50257,)and sha(sc)==rank['score_f32_sha256']and np.isfinite(a).all(),'actual first full-vocabulary score bytes')
   frames=[e for e in r['events']if e['stage']=='physical'and not e['prep']and e['position']==0];req([e['tick']for e in frames]==rec['physical_frame_ticks'],'actual first decision physical tick join')
   v=None
   if event:
    req(int(a.argmax())==rank['winner']==rec['argmax'],'actual first native argmax');hits=[]
    for e in r['events']:
     if e['stage']=='decoder_component'and e['pos']==0 and e['prefix']==[]:
      q=e['read'];b=tensor(q)
      if tensor_native_sha(b,q['shape'],q['dtype'])==rank['feature_sha256']:hits.append(np.frombuffer(b,dtype='<f4').copy())
    req(hits,'actual first committed read raw cap join');v=hits[-1]
   reads[m][k]=dict(event=event,read=v,score=a,first_ticks=len(frames),spikes=sum(float(arr(x['spikes']).sum())for x in frames),zone_ticks=sum(bool((arr(x['final'])>=0).any())for x in frames),score_sha=rank['score_f32_sha256'],read_sha=rank['feature_sha256'],first=rec['argmax'] if event else None)
  elif s=='mode_read_terminal':read_terminal[r['arm']]=r
  elif s=='terminal':terminal=r
 req(start and start['seed']==3663 and start['teacher_targets']==0 and start['actual_native_ca3_rows']==0,'actual source-only pristine cohort')
 sources={x['source']:x for x in start['event_sources']};req(len(sources)==12,'12 exact raw event sources')
 groups=collections.defaultdict(list);labels={}
 for k,x in sources.items():
  req(sha(x['raw'].encode())==x['raw_sha'],'actual source raw identity')
  key=json.loads(x['event_key']);labels[k]=key['label'];groups[x['group']].append(k)
 req(len(groups)==6 and all(len(v)==2 for v in groups.values()),'fixed six pair groups')
 # Only same-group labels differ while both refs/masses/names/context same.
 for g,ss in groups.items():
  a,b=(json.loads(sources[k]['event_key'])for k in ss)
  req(a['label']!=b['label'] and {k:v for k,v in a.items()if k!='label'}=={k:v for k,v in b.items()if k!='label'},'within-group label-only contrast')
 out={};q_by={};sdr_by={}
 for m in start['modes']:
  if m not in restores:continue
  rr=restores[m];req(rr['owner']==start['owner'] and rr['W']==start['W'] and rr['tick']==start['tick'] and rr['sidecar']==start['sidecar'],'actual pristine restore')
  if m not in memory:out[m]=dict(status='abstained',observations=len(obs[m]));continue
  req(set(obs[m])==set(sources) and len(writes[m])==12,'complete source-gated actual arm')
  q={};sd={};rows={};memoryrows={};drift=[]
  for i,r in enumerate(writes[m]):
   k=r['source'];o=obs[m][k];v=o['receipt'];src=sources[k]
   req(r['step']==i+1 and r['authority'] is True and r['source_sha']==src['raw_sha']==v['raw_sha'] and r['observation_sha']==o['receipt_sha'] and r['event_key']==src['event_key'] and r['stimulus_ids']==v['actual_retained_ids'] and r['actual_q']==v['actual_q'] and r['actual_q']['sha256']==v['actual_q_sha'],'actual source-qualified exact input observed-to-writer')
   req(v['owner_after']==v['owner_before']==start['owner'] and v['W_before']==v['W_after']==start['W'] and v['end_tick']-v['start_tick']==2,'source sensory actual no acquisition owner/tick budget')
   a=arr(r['actual_q']);b=arr(r['actual_pole_after']);s=arr(r['actual_source_sdr']);t=arr(r['actual_sdr_after'])
   req(a.shape==b.shape==(64,)and s.shape==t.shape==(2048,)and np.isfinite(a).all() and np.isfinite(b).all(),'actual q/pole and SDR shape')
   req(abs(np.linalg.norm(a)-1)<2e-6,'unit actual observed q')
   if i:req(r['before']==writes[m][i-1]['after'] and r['n_before']==writes[m][i-1]['n_after'],'actual memory writer before/after')
   req(r['n_after']-r['n_before']==(0 if r['merged'] else 1),'actual native merge count')
   if not r['merged']:req(np.array_equal(a,b)and np.array_equal(s,t),'actual new row exact source q/SDR')
   q[k]=a;sd[k]=s;rows[k]=r['row'];memoryrows[r['row']]=(b,t)
   drift.append(dict(source=k,row=r['row'],merged=r['merged'],q_to_pole=cosine(a,b),sdr_to_row_jaccard=jaccard(s,t),source_sdr_nnz=int(np.count_nonzero(s)),row_sdr_nnz=int(np.count_nonzero(t)),retained=len(r['stimulus_ids'])))
  mt=memory[m];req(mt['actual_rows']==len(memoryrows) and mt['writes']==12,'actual rows count')
  # Actual last write row (not inferred whole bank) is valid absent further writes.
  allpairs=[];nearest=[]
  for a,b in itertools.combinations(q,2):
   g1,g2=sources[a]['group'],sources[b]['group'];inter,adj=overlap(sd[a],sd[b]);allpairs.append(dict(a=a,b=b,same_group=g1==g2,same_label=labels[a]==labels[b],q_cosine=cosine(q[a],q[b]),sdr_jaccard=jaccard(sd[a],sd[b]),sdr_intersection=inter,sdr_chance_adjusted_containment=adj,same_row=rows[a]==rows[b]))
  for k in q:
   n1=max((z for z in q if z!=k),key=lambda z:cosine(q[k],q[z]));n2=max((z for z in sd if z!=k),key=lambda z:jaccard(sd[k],sd[z]));p,t=memoryrows[rows[k]]
   nearest.append(dict(source=k,nearest_q=n1,nearest_q_same_group=sources[k]['group']==sources[n1]['group'],nearest_sdr=n2,nearest_sdr_same_group=sources[k]['group']==sources[n2]['group'],final_assigned_pole_cos=cosine(q[k],p),final_assigned_sdr_jaccard=jaccard(sd[k],t)))
  cats={}
  for name,pred in [('within_group_label_contrast',lambda a:a['same_group']),('cross_group_same_label',lambda a:not a['same_group']and a['same_label']),('cross_group_different_label',lambda a:not a['same_group']and not a['same_label'])]:
   vv=[a for a in allpairs if pred(a)];cats[name]=dict(q=stat([a['q_cosine']for a in vv]),sdr=stat([a['sdr_jaccard']for a in vv]),sdr_intersection=stat([a['sdr_intersection']for a in vv]),sdr_chance_adjusted_containment=stat([a['sdr_chance_adjusted_containment']for a in vv]),same_row=sum(a['same_row']for a in vv))
  out[m]=dict(status='complete_restored',rows=mt['actual_rows'],merges=sum(r['merged']for r in writes[m]),ambiguous_rows=mt['ambiguous_rows'],per_write=drift,nearest=nearest,nearest_q_same_group=sum(x['nearest_q_same_group']for x in nearest),nearest_sdr_same_group=sum(x['nearest_sdr_same_group']for x in nearest),pair_categories=cats,allpairs=allpairs,actual_qualified_routes=sum(x['qualified']for x in route[m].values()),actual_typed_routes=sum(x['typed']and x['qualified']for x in route[m].values()),actual_read_panels=len(route[m]),actual_eventful_reads=sum(x['eventful']for x in route[m].values()))
  q_by[m]=q;sdr_by[m]=sd
 matched={};base_parity=None
 if 'stock'in q_by and 'common_base'in q_by:
  base_parity=dict(event_q_exact=sum(np.array_equal(q_by['stock'][k],q_by['common_base'][k])for k in sources),event_sdr_exact=sum(np.array_equal(sdr_by['stock'][k],sdr_by['common_base'][k])for k in sources),first_read_exact=sum(reads['stock'][k]['read_sha']==reads['common_base'][k]['read_sha']for k in reads['stock'] if k in reads['common_base']),first_score_exact=sum(reads['stock'][k]['score_sha']==reads['common_base'][k]['score_sha']for k in reads['stock']if k in reads['common_base']))
 for fac in ('ref','mass'):
  if fac not in q_by or fac+'_sham'not in q_by or 'common_base'not in q_by:continue
  sham=fac+'_sham';base='common_base';d=[]
  for k in sources:
   u,v,b=q_by[fac][k],q_by[sham][k],q_by[base][k];s,t,z=sdr_by[fac][k],sdr_by[sham][k],sdr_by[base][k]
   a=next(x for x in out[fac]['per_write']if x['source']==k);c=next(x for x in out[sham]['per_write']if x['source']==k)
   req(a['retained']==c['retained'],'matched actual retained cardinality')
   d.append(dict(source=k,q_treatment_sham_cos=cosine(u,v),q_treatment_common_cos=cosine(u,b),q_sham_common_cos=cosine(v,b),sdr_treatment_sham_jaccard=jaccard(s,t),sdr_treatment_common_jaccard=jaccard(s,z),sdr_sham_common_jaccard=jaccard(t,z),sdr_nnz_treatment=int(np.count_nonzero(s)),sdr_nnz_sham=int(np.count_nonzero(t))))
  read_contrasts=[]
  for k in sorted(set(reads[fac])&set(reads[sham])&set(reads[base])):
   u,v,b=reads[fac][k],reads[sham][k],reads[base][k];both=u['event']and v['event'];read_contrasts.append(dict(source=k,both_eventful=both,treatment_qualified_route=route[fac][k]['qualified'],sham_qualified_route=route[sham][k]['qualified'],read_cos=cosine(u['read'].astype(np.float64),v['read'].astype(np.float64))if both else None,score_l2=float(np.linalg.norm(u['score'].astype(np.float64)-v['score'].astype(np.float64))),same_first_token=u['first']==v['first'],same_read_sha=u['read_sha']==v['read_sha'],same_score_sha=u['score_sha']==v['score_sha'],treatment_ticks=u['first_ticks'],sham_ticks=v['first_ticks'],treatment_spikes=u['spikes'],sham_spikes=v['spikes'],common_spikes=b['spikes'],treatment_zonal_ticks=u['zone_ticks'],sham_zonal_ticks=v['zone_ticks']))
  matched[fac]=dict(actual_read_contrasts=read_contrasts,per_source=d,summary={x:stat([y[x]for y in d])for x in d[0]if x!='source'},pair_geometry_difference={k:{'q_mean_delta':out[fac]['pair_categories'][k]['q']['mean']-out[sham]['pair_categories'][k]['q']['mean'],'sdr_mean_delta':out[fac]['pair_categories'][k]['sdr']['mean']-out[sham]['pair_categories'][k]['sdr']['mean'],'absolute_intersection_mean_delta':out[fac]['pair_categories'][k]['sdr_intersection']['mean']-out[sham]['pair_categories'][k]['sdr_intersection']['mean'],'chance_adjusted_containment_mean_delta':out[fac]['pair_categories'][k]['sdr_chance_adjusted_containment']['mean']-out[sham]['pair_categories'][k]['sdr_chance_adjusted_containment']['mean']}for k in out[fac]['pair_categories']})
 return dict(raw_complete_prefix_sha=h.hexdigest(),records=n,partial_trailing_bytes=partial,terminal=terminal,completed_modes=out,stock_common_base_parity=base_parity,matched=matched,scope='actual source-only q/SDR geometry and native memory storage mechanism, no teacher/knowledge. Cross-group ref/mass/name/context covary; same-group label-only contrast does not isolate ref/mass semantics. Treatment/sham common lexical base same source/retained count; causality only assigned source occurrence treatment, not learned semantics.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=audit(a.raw);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['records'],list(d['completed_modes']),list(d['matched']),d['terminal']['status']if d['terminal']else'PARTIAL')
