#!/usr/bin/env python3
"""Independent actual V20 initial parity / chart-statistic stream contrast.
No native owner, no label-driven selection of source geometry.
"""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np
MODES=('factorized_fixed','factorized_adaptive','factorized_deranged');FIELDS=('actual','ranks','receipts','events','owner_after','W_after','sidecar_after','expected','exact')
def req(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def vec(r):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(r['dtype']=='float32'and r['shape']==[64]and a.shape==(64,)and sha(b)==r['sha256']and np.isfinite(a).all(),'actual native64 q bytes');return a.astype(np.float64)
def stat(xs):return dict(n=len(xs),median=float(np.median(xs)),min=float(min(xs)),max=float(max(xs)))if xs else dict(n=0)
def run(raw,official):
 f=json.loads(official.read_text());h=hashlib.sha256();pre=collections.defaultdict(dict);train=collections.defaultdict(list);queries=collections.defaultdict(list);states={};start=terminal=None;published=[];n=0
 with raw.open('rb') as stream:
  for l in stream:
   req(l.endswith(b'\n'),'complete actual raw boundary');h.update(l);n+=1;r=json.loads(l);st=r['stage'];m=r.get('arm')
   if st=='start':start=r
   if st=='terminal':terminal=r
   if st=='panel'and r['tag']=='pre'and m in MODES:pre[m][r['key']]={k:sha(canon(r[k]))for k in FIELDS}
   if st=='source_transport'and m in MODES and r.get('chart_observation'):
    o=r['observation'];x=vec(r['input']);z=vec(r['delivered']);req(r['training_scope'] is True and o['q_sha']==r['input']['sha256'] and o['observation_index']==len(train[m])+1 and o['state']['observed']==o['observation_index'] and r['status']=='transported','actual first train observation raw q/state index');req(r['preparation_ordinal']==(len(train[m])%24)+1,'actual first ordinal by fixed wave');train[m].append(dict(source=r['source'],index=o['observation_index'],assigned_ref=o['assigned_ref'],assigned_role=o['assigned_role'],key=o['observed_key'],q_sha=o['q_sha'],input=x,delivered=z,identity_anchor_sha=r['identity_anchor_sha'],role_sha=o['state']['adapted_role_sha'],role_cos=o['state']['role_cosine'],role_overlap=o['state']['role_identity_overlap']))
   if st=='train_query'and m in MODES:queries[m].append(r)
   if st=='arm_terminal'and m in MODES:states[m]=r['chart_summary']
 req(f['raw_sha']==h.hexdigest() and start and terminal is not None,'exact frozen terminal raw audit prerequisite');initial={};contrasts={};native_query_contrasts={}
 for m in MODES[1:]:
  aa,bb=pre['factorized_fixed'],pre[m];keys=set(aa)&set(bb);initial[m]=dict(aligned=len(keys),exact_fields={k:sum(aa[s][k]==bb[s][k]for s in keys)for k in FIELDS})
  a,b=train['factorized_fixed'],train[m];rows=[]
  for x,y in zip(a,b):
   req(x['source']==y['source']and x['key']==y['key']and x['index']==y['index'],'actual same scheduled source/role observation index');rows.append(dict(source=x['source'],index=x['index'],input_sha_equal=x['q_sha']==y['q_sha'],input_l2=float(np.linalg.norm(x['input']-y['input'])),delivered_l2=float(np.linalg.norm(x['delivered']-y['delivered'])),identity_anchor_equal=x['identity_anchor_sha']==y['identity_anchor_sha'],role_stat_sha_equal=x['role_sha']==y['role_sha'],assigned_equal=(x['assigned_ref'],x['assigned_role'])==(y['assigned_ref'],y['assigned_role'])))
  qrows=[]
  for x,y in zip(queries['factorized_fixed'],queries[m]):
   req(x['key']==y['key']and x['wave']==y['wave']and x['lesson']==y['lesson']and x['source_ids']==y['source_ids'],'same actual native train query source order');px=[e for e in x['events']if e['stage']=='physical'];py=[e for e in y['events']if e['stage']=='physical'];req(len(px)==len(py),'same actual native preparation tick count');qrows.append(dict(source=x['key'],wave=x['wave'],lesson=x['lesson'],raw_query_equal=x['q_raw']==y['q_raw'],selected_row_indices_equal=x['indices']==y['indices'],selected_q_equal=x['q']==y['q'],selected_poles_equal=x['poles']==y['poles'],actual_events_equal=x['events']==y['events'],physical_inputs_equal=[e['input']for e in px]==[e['input']for e in py],physical_spikes_equal=[e['spikes']for e in px]==[e['spikes']for e in py],physical_mesh_equal=[e['mesh']for e in px]==[e['mesh']for e in py],selected_q_l2=float(np.linalg.norm(vec(x['q'])-vec(y['q'])))))
  native_query_contrasts[m]=dict(aligned=len(qrows),counts={k:sum(r[k]for r in qrows)for k in qrows[0]if k.endswith('_equal')}if qrows else {},selected_q_l2=stat([r['selected_q_l2']for r in qrows]),rows=qrows)
  contrasts[m]=dict(aligned=len(rows),same_input_sha=sum(x['input_sha_equal']for x in rows),same_identity_anchor=sum(x['identity_anchor_equal']for x in rows),same_adapted_role_stat_sha=sum(x['role_stat_sha_equal']for x in rows),same_assigned_key=sum(x['assigned_equal']for x in rows),input_l2=stat([x['input_l2']for x in rows]),delivered_l2=stat([x['delivered_l2']for x in rows]),rows=rows)
 terminal_blocks={}
 for m,z in states.items():
  q=train[m];req(len(q)==72 and z['observed']==72 and z['counts']==[[9,9]]*4 and z['adapted_role_sha']==q[-1]['role_sha'],'exact complete chart observation state summary');terminal_blocks[m]=dict(summary=z,role_cosine_range=stat([x['role_cos']for x in q]),role_identity_overlap_max=max(abs(x['role_overlap'])for x in q),identity_anchor_count=len({x['identity_anchor_sha']for x in q}))
 return dict(raw_sha=h.hexdigest(),records=n,terminal_status=terminal['status'],initial_fixed_vs_modes=initial,actual_training_stream_vs_fixed=contrasts,actual_native_train_query_vs_fixed=native_query_contrasts,chart_final=terminal_blocks,scope='actual geometry mechanism only, exact source and differing endogenous q acknowledged; not independent efficacy or semantic-specific superiority')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--audit',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw,a.audit);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print({m:(x['aligned'],x['same_input_sha'],x['same_identity_anchor'],x['same_adapted_role_stat_sha'])for m,x in d['actual_training_stream_vs_fixed'].items()})
