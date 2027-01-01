"""Recompute archived HDC174 common root, actual native receipts, causal ablation counts."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH
from receipt_serialization import equal
from verify_native_map import inspect_query
def verify(path,reference):
 raw=path.read_bytes();x=json.loads(raw);refraw=reference.read_bytes();r=json.loads(refraw)
 require(x['status']=='complete' and x['root_restored'] and not x.get('failure')and x['source_pins']==r['source_pins']==PINNED and r['status']=='complete' and r['root_restored'],'complete pinned roots')
 require(x['root_sha']==r['root_sha'] and x['reference_sha']==hashlib.sha256(refraw).hexdigest() and x['fork_root']==r['fork_root'],'actual original native root parity')
 require(tuple(x['A'])==A and tuple(x['AH'])==AH and tuple(x['B'])==B and tuple(x['BH'])==BH,'fixed source split')
 require(x['A_gate']['full']and all(equal(v,r['A_evaluations'][k])for k,v in x['A_evaluations'].items()),'actual common A exact')
 a=x['B_arms']['source_synaptic_bank'];rr=r['B_arms']['identity_context']
 require(a['root']==a['fork_restored']==x['fork_root'] and a['A_pre_exact'] and equal(a['B_zero'],rr['B_zero']),'exact fork and initial B')
 require([(l['wave'],l['sid'])for l in a['lessons']]==[(w,s)for w in range(1,4)for s in B],'matched actual lessons')
 require([l['ticks']for l in a['lessons']]==[l['ticks']for l in rr['lessons']]==a['reference_ticks'],'matched physical teaching ticks')
 writes=[l['bank_write']for l in a['lessons']]
 require(all(l['base_W']==a['base_W'] and l['bank_write']['source']==l['sid'] and l['native_status']['training_status']=='fully_trained' and len(l['writes'])==1 and l['preparation'][0]['bound']for l in a['lessons']),'actual source teacher isolated W')
 require(all(w['payload_bytes']==w['columns']*2072 for w in writes)and writes[-1]['payload_bytes']==a['final_bank']['payload_bytes'] and a['final_bank']['commits']==len(writes)==12,'private absolute column accounting')
 require(all(t['admitted'] and t['before']!=t['after']for t in a['source_bank_trace']if t['writing']) and sum(int(t['writing'])for t in a['source_bank_trace'])==12,'source-qualified private writes')
 def counts(rows):
    require(tuple(rows)==A+AH+B+BH,'fixed complete evaluation panel')
    for v in rows.values():inspect_query(v)
    return dict(A=sum(rows[s]['correct']for s in A+AH),B=sum(rows[s]['correct']for s in B+BH),ticks=sum(z['ticks']for z in rows.values()))
 out={k:counts(v)for k,v in a['evaluations'].items()}
 off=counts(a['bank_disabled']);on=counts(a['bank_reenabled']);require(equal(a['bank_reenabled'],a['evaluations']['B3']) and a['repeat_exact'],'actual same-owner repeat')
 require(a['outcome']==a['reference_outcome']==rr['outcome'] and out['B3']['A']==a['outcome']['A_all'] and out['B3']['B']==a['outcome']['B_all'],'independent final source counts')
 shadows={}
 for phase,s in a['actual_packed_score_shadow'].items():
    rows=s['rows'];require(len(rows)==6 and {t['source']for t in rows}==set(B+BH),'complete actual source score shadow')
    require(all(t['exact'] and t['strict_sha']==t['packed_sha'] and t['strict_sha']==a['evaluations'][phase][t['source']]['rows'][0]['scores_sha'] and t['bit_mismatches']==0 for t in rows),'actual full-rank shadow parity')
    shadows[phase]=len(rows)
 cross=a['observed_score_crossover'];require(len(cross['rows'])==12 and cross['B1_W_pins']['old']==cross['B3_W_pins']['old']==a['base_W'],'observed fixed old W')
 for t in cross['rows']:
    require(t['B1_W1']['scores_sha']==a['evaluations']['B1'][t['source']]['rows'][0]['scores_sha'] and t['B3_W3']['scores_sha']==a['evaluations']['B3'][t['source']]['rows'][0]['scores_sha'],'actual observed crossover anchors')
 for k,v in a['negative'].items():inspect_query(v)
 neg_trace=[t for t in a['source_bank_trace']if t['source']in a['negative']]
 require({t['source']for t in neg_trace}==set(a['negative'])and all(not t['admitted'] and not t['writing'] and t['before']==t['after']for t in neg_trace),'no negative source-private admission; geometric map alone is not authority')
 return dict(status='verified_archived_receipts',source_sha=hashlib.sha256(raw).hexdigest(),reference_sha=hashlib.sha256(refraw).hexdigest(),root_restored=True,common_A_exact=True,lessons=len(writes),teach_ticks=sum(l['ticks']for l in a['lessons']),private_columns=writes[-1]['columns'],private_bytes=writes[-1]['payload_bytes'],evaluations=out,disabled=off,reenabled=on,shadow=shadows,negative_correct=sum(v['correct']for v in a['negative'].values()),negative_count=len(a['negative']),old_W_exact=True)
if __name__=='__main__':Path(sys.argv[3]).write_text(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2])),indent=2)+'\n')
