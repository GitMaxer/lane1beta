#!/usr/bin/env python3
"""Posttest physically witnessed chronology trajectories, source-only joins and no native owner."""
import argparse,base64,collections,hashlib,itertools,json,statistics,struct
from pathlib import Path
import numpy as np

D=Path(__file__).parent
FIELDS=('input','spikes','mesh','router')
PINNED={'e':'10f5eaecabbe645b128b20341781cc96ca3a120dd011754a0c2aeb184c5ef6a5','c':'3a26a74d651cba07528ee7a01f2f9b583bf515e6571e4784be0153ff63cf9e98'}
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def tensor(x):
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256'];a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert np.isfinite(a).all();return a.astype(np.float64).ravel()
def typed_sha(x):
 # Exact tensor-only framing from pinned trainer_handoff.data_sha256, no owner/torch required.
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256'];v=str(('torch.'+x['dtype'],tuple(x['shape']))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(v))+v)
def literal(src):
 raw=src['raw'].encode();assert sha(raw)==src['raw_sha'] and b''.join(base64.b64decode(x,validate=True)for x in src['bpe']['pieces_b64'])==b' '+raw
 for e in src['events']:
  x=e['span'];assert raw[x['start']:x['end']]==x['literal'].encode();assert e['position'] in (0,1)
 q=src['query']['span'];assert raw[q['start']:q['end']]==q['literal'].encode()
 return tuple(e['span']['literal'] for e in src['events'])
def source_pair(a,b,axis):
 assert a['group']==b['group']and a['split']==b['split']and a['ref_set']==b['ref_set'];ba,bb=a['bits'],b['bits'];assert [i for i in range(3)if ba[i]!=bb[i]]==[axis]
 La,Lb=literal(a),literal(b)
 if axis==0:assert La==Lb[::-1] and a['ordered_events']==b['ordered_events'][::-1] and a['query']['span']['literal']==b['query']['span']['literal']
 elif axis==1:assert La!=Lb and a['ordered_events']==b['ordered_events'] and a['query']['span']['literal']==b['query']['span']['literal']
 else:assert La==Lb and a['ordered_events']==b['ordered_events'] and a['query']['marker']['literal']!=b['query']['marker']['literal']
 return True

def physical(events):
 # Do not use any target/score/prefix input. Actual physical event position marks the native frame boundary only.
 fs=[]
 for e in events:
  if e['stage']!='physical'or(not e['prep']and e['position']!=0):continue
  arr={k:tensor(e[k])for k in FIELDS};assert tuple(e['spikes']['shape'])==(4,1,256) and tuple(e['mesh']['shape'])==(1,256) and tuple(e['router']['shape'])==(1,64) and tuple(e['input']['shape'])==(64,)
  fs.append(dict(prep=e['prep'],tick=e['tick'],arr=arr,receipt={k:dict(shape=e[k]['shape'],dtype=e[k]['dtype'],sha=e[k]['sha256'],nonzero=int(np.count_nonzero(arr[k])))for k in FIELDS}))
 return fs

def extract(r,source,kind):
 sc=r['chronology'];selected=[x for x in sc if x['stage']=='chronology_selected'];prep=[x for x in sc if x['stage']=='chronology_prepared'];dec=[x for x in sc if x['stage']=='chronology_decoder'];assert len(selected)==len(prep)==len(dec)==1
 s,p,d=selected[0],prep[0],dec[0];assert all(x['source']==source['source_id']and x['source_sha']==source['raw_sha']for x in(s,p,d))and s['rows'][0]!=s['rows'][1] and p['qualified'] and d['actual']==d['native'] and not d['modified'];assert p['order'] in ([0,1],[1,0]);fs=physical(r['events']);pre=[f for f in fs if f['prep']];on=[f for f in fs if not f['prep']];assert len(pre)==3 and len(on)>0
 for z in s['selected']:tensor(z)
 tensor(d['native']);assert [f['receipt']['input']['sha']for f in pre]==p['input_sha'] and [s['selected'][i]['sha256']for i in p['order']]==p['input_sha'][:2]
 # Native motor receipt exact in G13e; for G13c exact prior independent audit pins the original derived physical package.
 if 'prep_options' in r:
  po=r['prep_options'];assert len(po)==1;assert [z['sha256']for z in po[0]['actual_poles']]+[po[0]['native_derived_motor']['sha256']]==p['input_sha'];tensor(po[0]['native_derived_motor'])
 if kind=='teacher':
  assert r['actual_pair_source']['exact']and r['pending_credit_quiescent'] and len(r['pre_prediction_guards'])==2 and all(x['route']['qualified']for x in r['pre_prediction_guards']) and s['qualified_source_evidence'];assert len(on)==4
  # Do not claim same owner after independently trained history. First native input q exactly guarded.
  assert r['pre_prediction_guards'][0]['actual_teacher_q']==d['native'];eventful=bool(r['writer_receipts'][0]['scored']);rd=None
 else:
  if 'read_route_proof'in r:assert r['read_route_proof']['qualified'] and s['qualified_source_evidence']
  # Commit join: only availability and feature receipt, no logit/target/winner used.
  rank=[x for x in r['ranks']if x['position']==0 and x['prefix']==[]];assert len(rank)==1;eventful=bool(rank[0]['eventful']);z=[x['read']for x in r['events']if x['stage']=='decoder_component'and x['pos']==0 and x['prefix']==[] and typed_sha(x['read'])==rank[0]['feature_sha256']];rd=z[-1]if eventful and z else None;assert eventful==bool(rd)
  if 'committed_first_read'in r:assert bool(r['committed_first_read'])==bool(rd) and (rd is None or rd['sha256']==r['committed_first_read']['read_sha'])
  assert [f['tick']for f in on]==r['receipts'][0]['physical_frame_ticks']
 return dict(source=source['source_id'],group=source['group'],split=source['split'],bits=source['bits'],arm=r['arm'],lesson=r.get('lesson'),wave=r.get('wave'),owner=r.get('owner_after'),W=r.get('W_after'),source_rows=s['rows'],input_order=p['order'],q_sha=d['native']['sha256'],pole_sha=p['input_sha'][:2],motor_sha=p['input_sha'][2],pre=pre,on=on,eventful=eventful,read=None if rd is None else tensor(rd),read_sha=None if rd is None else rd['sha256'],ledger=r.get('ledger_after'))

def distance(x,y):
 assert x.shape==y.shape
 nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y));m=max(nx,ny)
 return dict(relative_l2=None if m==0 else float(np.linalg.norm(x-y)/m),cosine=None if nx==0 or ny==0 else float(np.dot(x.ravel(),y.ravel())/(nx*ny)),left_norm=nx,right_norm=ny,exact=bool(np.array_equal(x,y)))
def compare_frames(a,b,k):
 if len(a)!=len(b)or not a:return dict(available=False,left_n=len(a),right_n=len(b))
 x=np.stack([f['arr'][k]for f in a]);y=np.stack([f['arr'][k]for f in b]);dyn=distance(x,y);bag=distance(x.mean(axis=0),y.mean(axis=0));last=distance(x[-1],y[-1]);swap=distance(x,y[[1,0,*range(2,len(y))]])if len(y)>=2 else None
 return dict(available=True,n=len(x),ordered=dyn,bag=bag,static_last=last,swap_first_two=swap,dynamic_over_bag=None if dyn['relative_l2'] is None or bag['relative_l2'] is None else dyn['relative_l2']-bag['relative_l2'],exact_frame_bytes=[f['receipt'][k]['sha']for f in a]==[f['receipt'][k]['sha']for f in b])
def compare(a,b,tag,axis=None,require_same_owner=False):
 if require_same_owner:assert a['owner']==b['owner'] and a['W']==b['W'] and a['ledger']==b['ledger']
 sec={}
 for name,x,y in [('events',a['pre'][:2],b['pre'][:2]),('motor',a['pre'][2:],b['pre'][2:]),('onset',a['on'],b['on']),('complete',a['pre']+a['on'],b['pre']+b['on'])]:sec[name]={k:compare_frames(x,y,k)for k in FIELDS}
 r=dict(tag=tag,left=a['source'],right=b['source'],left_arm=a['arm'],right_arm=b['arm'],left_lesson=a['lesson'],right_lesson=b['lesson'],wave=a['wave'],group=a['group'],split=a['split'],axis=axis,same_owner=require_same_owner,same_decoder=a['q_sha']==b['q_sha'],same_rows=a['source_rows']==b['source_rows'],opposite_rows=a['source_rows']==b['source_rows'][::-1],same_pole_package=a['pole_sha']==b['pole_sha'],reverse_pole_package=a['pole_sha']==b['pole_sha'][::-1],same_motor=a['motor_sha']==b['motor_sha'],left_eventful=a['eventful'],right_eventful=b['eventful'],static_read=distance(a['read'],b['read'])if a['read'] is not None and b['read'] is not None else None,sections=sec)
 return r

def read_raw(path,kind,sources):
 h=hashlib.sha256();panels={};teach={};obs=[];chosen={'baseline_ordered','baseline_query_last','ordered_natural','ordered_reverse_view','reverse_natural','reverse_reverse_view'}if kind=='e' else {'base_source_qualified','base_order_sham'}
 with path.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l);st=r['stage']
   if st=='event_observation':
    z=r['receipt'];fs=physical(z['actual_events']);obs.append(dict(source=r['source'],frames=[x['receipt'] for x in fs],all_spike_mesh_zero=all(x['receipt']['spikes']['nonzero']==x['receipt']['mesh']['nonzero']==0 for x in fs)))
   elif st=='panel'and r['arm'] in chosen:panels[r['arm'],r['key']]=extract(r,sources[r['key']],'panel')
   elif kind=='e'and st=='lesson_complete'and r['arm'] in ('ordered','reverse'):teach[r['arm'],r['lesson']]=extract(r,sources[r['key']],'teacher')
 assert h.hexdigest()==PINNED[kind]
 return panels,teach,obs

def summary(pairs):
 by=collections.defaultdict(list)
 for r in pairs:by[r['tag'],r['split']].append(r)
 out={}
 def med(x):return statistics.median(x)if x else None
 for (tag,split),rs in sorted(by.items()):
  sec={}
  for s in ('events','motor','onset','complete'):
   g={}
   for k in FIELDS:
    vals=[r['sections'][s][k]for r in rs if r['sections'][s][k]['available']];dy=[x['ordered']['relative_l2']for x in vals if x['ordered']['relative_l2']is not None];bg=[x['bag']['relative_l2']for x in vals if x['bag']['relative_l2']is not None];db=[x['dynamic_over_bag']for x in vals if x['dynamic_over_bag']is not None]
    g[k]=dict(equal_length=len(vals),signal_pairs=len(dy),ordered_nonzero=sum(x>1e-12 for x in dy),ordered_median=med(dy),bag_median=med(bg),dynamic_over_bag_median=med(db),dynamic_over_bag_gt_001=sum(x>.01 for x in db),exact_pairs=sum(x['exact_frame_bytes']for x in vals))
   sec[s]=g
  static=[r['static_read']['relative_l2']for r in rs if r['static_read'] and r['static_read']['relative_l2']is not None]
  out.setdefault(tag,{})[split]=dict(n=len(rs),source_groups=sorted({r['group']for r in rs}),same_decoder=sum(r['same_decoder']for r in rs),reverse_poles=sum(r['reverse_pole_package']for r in rs),same_motor=sum(r['same_motor']for r in rs),both_eventful=sum(r['left_eventful']and r['right_eventful']for r in rs),static_read_pairs=len(static),static_read_median=med(static),sections=sec)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--g13e',type=Path,required=True);p.add_argument('--g13c',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();packet=json.loads((D/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());sources={r['source_id']:r for r in packet['rows']};idx={(r['group'],*r['bits']):r['source_id']for r in sources.values()};assert len(idx)==len(sources)==48
 for r in sources.values():literal(r);assert r['split']==('fit'if r['group']<2 else'cal'if r['group']<4 else'heldout')
 ep,et,eo=read_raw(a.g13e,'e',sources);cp,ct,co=read_raw(a.g13c,'c',sources);assert len(et)==96
 aud_c=json.loads((D/'G13C_3659_REPEAT_BPE_AUDIT.json').read_text());assert aud_c['raw_sha256']==PINNED['c'] and aud_c['physical_reverse_qualified']==6 and aud_c['physical_reverse_matches_opposite_both']==6
 pairs=[]
 def pair(x,y,tag,axis=None,same=True):
  if axis is not None:source_pair(sources[x['source']],sources[y['source']],axis)
  q=compare(x,y,tag,axis,same);pairs.append(q);return q
 for g in range(6):
  for t in (0,1):
   aa,bb=idx[g,0,t,0],idx[g,1,t,0];pair(ep['baseline_ordered',aa],ep['baseline_ordered',bb],'e_baseline_order',0)
  for o in (0,1):
   aa,bb=idx[g,o,0,0],idx[g,o,1,0];pair(ep['baseline_ordered',aa],ep['baseline_ordered',bb],'e_baseline_paraphrase',1);zz=idx[g,o,0,1];pair(ep['baseline_ordered',aa],ep['baseline_query_last',zz],'e_baseline_marker',2)
   ca=cp['base_source_qualified',aa];cb=cp['base_order_sham',aa];assert ca['q_sha']==cb['q_sha'] and ca['source_rows']==cb['source_rows'] and ca['pole_sha']==cb['pole_sha'][::-1] and ca['motor_sha']!=cb['motor_sha'];pair(ca,cb,'c_same_source_reverse')
   op=idx[g,1-o,0,0];pair(cb,cp['base_source_qualified',op],'c_reversed_vs_opposite',0)
   for arm in ('ordered','reverse'):
    ea=ep[arm+'_natural',aa];eb=ep[arm+'_reverse_view',aa];assert ea['q_sha']==eb['q_sha'] and ea['source_rows']==eb['source_rows'] and ea['pole_sha']==eb['pole_sha'][::-1] and ea['motor_sha']!=eb['motor_sha'];pair(ea,eb,'e_trained_'+arm+'_same_source_reverse');pair(eb,ep[arm+'_natural',op],'e_trained_'+arm+'_reverse_vs_opposite',0)
  aa,bb=idx[g,0,0,0],idx[g,1,0,0];pair(cp['base_source_qualified',aa],cp['base_source_qualified',bb],'c_literal_order',0)
 for lesson in range(1,49):
  a0,b0=et['ordered',lesson],et['reverse',lesson];assert a0['source']==b0['source'] and a0['q_sha']==b0['q_sha'] and a0['source_rows']==b0['source_rows'] and a0['pole_sha']==b0['pole_sha'][::-1] and a0['motor_sha']!=b0['motor_sha'];pair(a0,b0,'e_teacher_intervention_wave'+str(a0['wave']),same=False)
 for arm in ('ordered','reverse'):
  m={(r['wave'],r['source']):r for (aa,_),r in et.items()if aa==arm}
  for w in range(1,7):
   for g in range(4):
    aa,bb=idx[g,0,0,0],idx[g,1,0,0];pair(m[w,aa],m[w,bb],'e_teacher_'+arm+'_literal_wave'+str(w),0,same=False)
 out=summary(pairs);gates={}
 for spl in ('fit','cal','heldout'):
  od=out['e_baseline_order'][spl];pa=out['e_baseline_paraphrase'][spl];gg={}
  for field in ('spikes','mesh'):
   v=od['sections']['complete'][field];b=pa['sections']['complete'][field];x=v['ordered_median'];y=b['ordered_median'];gg[field]=dict(nonzero_ge3=v['ordered_nonzero']>=3,order_gt_twice_paraphrase=x is not None and y is not None and x>2*y,dynamic_over_bag_ge3=v['dynamic_over_bag_gt_001']>=3)
  # Both actual output representations qualify, not input or direct router only.
  baseline_pass=all(all(v.values())for v in gg.values());teacher=out['e_teacher_intervention_wave1'].get(spl);teacher_pass=bool(teacher and teacher['both_eventful']>=3 and all(teacher['sections']['complete'][k]['ordered_nonzero']>=3 and teacher['sections']['complete'][k]['dynamic_over_bag_gt_001']>=3 for k in ('spikes','mesh')))
  gates[spl]=dict(output=gg,baseline_pass=baseline_pass,teacher_wave1_pass=teacher_pass)
 # Gate uses FIT/CAL only. Held remains evaluation, not selection. Isolated anchors impossible if all silent.
 candidate=all(gates[s]['baseline_pass']and gates[s]['teacher_wave1_pass']for s in ('fit','cal'));isolated=(not all(x['all_spike_mesh_zero']for x in eo))
 result=dict(raw_pins=PINNED,protocol_sha=sha((D/'R18_ACTUAL_CHRONOLOGY_TRAJECTORY_PROTOCOL.md').read_bytes()),pairs=pairs,summary=out,baseline_teacher_gate=gates,prototype_qualified=candidate,isolated_physiological_anchor_available=isolated,isolated_event_obs={'G13e':eo,'G13c':co},caution='G13c distinct seed same physical source families; G13e teacher histories non-causal after first native lesson; full order includes actual derived motor change. Source bits are diagnostic pair keys only; no target or output values. Both-zero trajectories unavailable, no physiological anchor proof.')
 a.out.write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(dict(gates=gates,prototype_qualified=candidate,isolated_anchor=isolated,pairs=len(pairs),summary={k:out[k] for k in ('e_baseline_order','e_baseline_paraphrase','e_baseline_marker','c_same_source_reverse')}),sort_keys=True))
if __name__=='__main__':main()
