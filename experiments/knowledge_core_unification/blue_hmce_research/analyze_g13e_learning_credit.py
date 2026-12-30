#!/usr/bin/env python3
"""Posttest actual native teacher→free chronology credit, no owner or tuning."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np

def tensor(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert hashlib.sha256(b).hexdigest()==x['sha256']and np.isfinite(a).all();return a.astype(np.float64).ravel()
def geom(a,b):
 n=float(np.linalg.norm(a)*np.linalg.norm(b));return dict(cosine=float(np.dot(a,b)/n)if n>1e-12 else None,relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-30)))
def entry_read(r,pos):
 z=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==pos];return z[0]['read']if len(z)==1 else None

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();lessons={};credits={};panels={};query=[];term=None;refused=[]
 with a.raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l);st=r['stage']
   if st=='lesson_complete':lessons[(r['arm'],r['lesson'])]=r
   elif st=='native_pair_credit':credits[(r['arm'],r['lesson'])]=r['actual']
   elif st=='panel':panels[(r['arm'],r['key'])]=r
   elif st=='query_marker_read_only':query=r['pairs']
   elif st=='terminal':term=r
   elif st=='lesson_refused':refused.append(dict(arm=r['arm'],lesson=r['lesson'],key=r['key'],reason=r['reason'],actual_ticks=r['actual_ticks']))
 assert term;rows=[];by=collections.defaultdict(list);last={}
 for k,r in sorted(lessons.items()):
  cr=credits[k];wr=r['writer_receipts'];assert len(cr)==len(wr)==2
  out=dict(arm=r['arm'],lesson=r['lesson'],wave=r['wave'],source=r['key'],ticks=r['actual_ticks'],positions=[])
  for pos,(c,w)in enumerate(zip(cr,wr)):
   assert c['target_position']==w['position']==pos and c['target_token_id']==w['target'];out['positions'].append(dict(pos=pos,score_available=bool(c['mesh_event_available']),loss_status=c['loss_status'],loss=c['loss'],native_teacher_correct=bool(c['mesh_event_available']and c['predicted_before_update']==c['target_token_id']),actual_writer_norm=w['actual_applied_norm'],actual_matrix_changed=w['matrix_after']!=w['matrix_before']))
  by[(r['arm'],r['wave'])].append(out);last[(r['arm'],r['key'])]=r;rows.append(out)
 waves={}
 for (arm,w),v in by.items():
  z={}
  for pos in (0,1):
   rr=[x['positions'][pos]for x in v];loss=[x['loss']for x in rr if x['loss']is not None];z[str(pos)]=dict(n=len(rr),eventful=sum(x['score_available']for x in rr),teacher_correct=sum(x['native_teacher_correct']for x in rr),median_loss=float(np.median(loss))if loss else None,W_norm_sum=sum(x['actual_writer_norm']for x in rr),actual_matrix_changes=sum(x['actual_matrix_changed']for x in rr))
  waves.setdefault(arm,{})[str(w)]=z
 joins=[]
 for (arm,k),r in last.items():
  f=panels.get((arm+'_natural',k));alt=panels.get((arm+'_reverse_view'if arm!='stock'else arm+'_stock_view',k));t=entry_read(r,0);rec=dict(arm=arm,source=k,actual_teacher_last_wave=r['wave'],actual_teacher_first_correct=next(x for x in rows if x['arm']==arm and x['lesson']==r['lesson'])['positions'][0]['native_teacher_correct'],teacher_read_unique=t is not None,geometry_scope='last native teacher position vs later free read on trained owner; state/time differ, not same-owner counterfactual')
  if f:
   q=f.get('committed_first_read');fr=[x['read']for x in f['events']if x['stage']=='decoder_component'and x['pos']==0 and q and x['read']['sha256']==q['read_sha']];rec.update(natural_exact=f['exact'],natural_first_correct=bool(f['ranks']and f['ranks'][0]['eventful']and f['ranks'][0]['winner']==f['expected'][0]),natural_committed_read=bool(fr),natural_teacher_read_geometry=geom(tensor(t),tensor(fr[-1]))if t is not None and fr else None)
  if alt:
   q=alt.get('committed_first_read');ar=[x['read']for x in alt['events']if x['stage']=='decoder_component'and x['pos']==0 and q and x['read']['sha256']==q['read_sha']];rec.update(alternate_exact=alt['exact'],alternate_first_correct=bool(alt['ranks']and alt['ranks'][0]['eventful']and alt['ranks'][0]['winner']==alt['expected'][0]),alternate_committed_read=bool(ar),alternate_teacher_read_geometry=geom(tensor(t),tensor(ar[-1]))if t is not None and ar else None)
  joins.append(rec)
 marker=dict(pairs=len(query),qualified_routes=sum(r['qualified_routes']for r in query),raw_query_equal=sum(r['raw_query_equal']for r in query),native_concepts_equal=sum(r['actual_concepts_equal']for r in query),selected_rows_equal=sum(r['same_actual_selected_rows']for r in query),decoder_sum_equal=sum(r['same_native_decoder_sum']for r in query),prep_input_equal=sum(r['prep_inputs_equal']for r in query),prep_physical_equal=sum(r['prep_physical_equal']for r in query),eventful_committed_pairs=sum(r['committed_read_pair_available']for r in query),first_read_equal=sum(r['first_read_equal'] is True for r in query),first_full_score_equal=sum(r['first_score_equal'] is True for r in query))
 result=dict(raw_sha256=h.hexdigest(),terminal=term['status'],native_teacher_wave_metrics=waves,teacher_free_actual_read_joins=joins,query_marker_read_only=marker,refused_arms=refused,rows=rows,claim_boundary='posttest actual native spiking-only teacher event vs free visible-source expression; no hidden learned relation claim or held tuning; final teacher and free owner time differ');a.out.write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(dict(terminal=term['status'],teacher_wave_metrics=waves,query_marker=marker,refused=refused),sort_keys=True))
if __name__=='__main__':main()
