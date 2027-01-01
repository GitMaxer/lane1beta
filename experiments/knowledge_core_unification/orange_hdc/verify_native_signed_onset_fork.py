"""Independent archived native signed onset challenge source/score/physical verdict."""
import argparse,json,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH,EOS
from receipt_serialization import equal
from verify_native_map import inspect_query
from bpe_input import BPECodec
def run(path,reference,assets):
 raw=path.read_bytes();x=json.loads(raw);rr=reference.read_bytes();r=json.loads(rr)
 require(x['status']=='complete'and x['root_restored']and not x.get('failure')and x['root_sha']==r['root_sha']and x['reference_sha']==hashlib.sha256(rr).hexdigest()and x['source_pins']==r['source_pins']==PINNED and r['status']=='complete'and r['root_restored'],'exact original native reference and root')
 require(x['seed']==r['seed']==9081 and x['shape']==r['shape'] and (x['waves'],x['b_waves'])==(6,3),'fixed historical owner challenge')
 require(all(tuple(z[k])==v for z in (x,r)for k,v in (('A',A),('AH',AH),('B',B),('BH',BH))),'fixed native source split')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(tuple(panel.values()),rp.observed_facts());known=A+AH+B+BH;neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner')
 codec=BPECodec(assets);source={s:codec.tokens(panel[s].raw)[0]for s in known+neg};expected={s:truth[s]['response']if s in known else 'unknown'for s in known+neg};target={s:codec.tokens(expected[s].encode())[0]for s in known+neg}
 require(all(len(target[s])==1 and target[s][0]not in source[s] and expected[s].encode()not in panel[s].raw for s in known+neg),'teacher absent from actual observed BPE')
 checks=dict(queries=0,score_rows=0,feature_receipts=0,physical_frame_ticks=0,source_bpe_receipts=0)
 def preparation(s,row):
    require(row['preparation'] and tuple(row['preparation'][0]['actual_source_ids'])==source[s]and row['preparation'][0]['source_policy']=='source_only','independent actual BPE receipt');checks['source_bpe_receipts']+=1
 def query_panel(values,order):
    require(tuple(values)==order,'fixed actual query panel')
    for s,v in values.items():
      preparation(s,v);require(v['expected']==expected[s] and tuple(v['expected_ids'])==target[s]+(EOS,),'independent teacher and EOS inventory')
      _,f,c,t=inspect_query(v);checks['queries']+=1;checks['feature_receipts']+=f;checks['score_rows']+=c;checks['physical_frame_ticks']+=t
 def teacher(ls,ss,n):
    require([(l['wave'],l['sid'])for l in ls]==[(w,s)for w in range(1,n+1)for s in ss],'exact native source teacher order')
    for l in ls:
      s=l['sid'];preparation(s,l);require(len(l['writes'])==1 and l['preparation'][0]['bound'] and tuple(l['writes'][0]['native_response_content'])==target[s] and tuple(c['target']for c in l['credit'])==target[s]+(EOS,),'actual current physical teacher write and credit')
 def measure(values):
    query_panel(values,known)
    return dict(A=sum(values[s]['correct']for s in A+AH),B=sum(values[s]['correct']for s in B+BH),A_train=sum(values[s]['correct']for s in A),A_held=sum(values[s]['correct']for s in AH),B_train=sum(values[s]['correct']for s in B),B_held=sum(values[s]['correct']for s in BH),ticks=sum(z['ticks']for z in values.values()))
 for z in (x,r):teacher(z['A_lessons'],A,6);require(tuple(z['A_evaluations'])==('0','A2','A4','A6'),'all actual A checkpoints')
 xa={k:measure(v)for k,v in x['A_evaluations'].items()};ra={k:measure(v)for k,v in r['A_evaluations'].items()};a=xa['A6'];require(x['A_gate']['train']==a['A_train']and x['A_gate']['held']==a['A_held']and x['A_gate']['full']==(a['A']==6),'exact actual A gate')
 def metrics(ls):return dict(ticks=sum(l['ticks']for l in ls),scored=sum(c['local']is not None for l in ls for c in l['credit']),norm=sum(c['local']['applied_norm']for l in ls for c in l['credit']if c.get('local')is not None))
 rows=x['onset_receipts'];require(len(rows)==x['onset_counts']['changed']<=4096 and all(z['no_source_or_target_input']and abs(z['raw_norm']-z['signed_norm'])<1e-6 and all(type(t)is int for t in z['ticks']) for z in rows),'actual exact equal norm onset evidence')
 a0=metrics(x['A_lessons']);ar=metrics(r['A_lessons']);require(x['A_ticks_matched']==([l['ticks']for l in x['A_lessons']]==[l['ticks']for l in r['A_lessons']]),'independent matched A physical ticks')
 result=dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),reference_sha=hashlib.sha256(rr).hexdigest(),A6=a,reference_A6=ra['A6'],A_checkpoints=xa,reference_A_checkpoints=ra,actual_common_A_ticks=a0['ticks'],A_ticks_matched=x['A_ticks_matched'],A_scored=a0['scored'],reference_A_scored=ar['scored'],A_norm=a0['norm'],reference_A_norm=ar['norm'],onsets=len(rows),onset_counts=x['onset_counts'],receipt_counts=checks)
 if not x['A_gate']['full']:require(not x['B_arms'] and x['qualification']=='NO_A_GATE','no misleading B gate');return result
 b=x['B_arms']['identity_context'];refb=r['B_arms']['identity_context'];require(b['root']==b['fork_restored']==x['fork_root'] and b['A_pre_exact'],'exact native matching signed common fork')
 for arm in (b,refb):teacher(arm['lessons'],B,3);query_panel(arm['B_zero'],B+BH)
 final=b['evaluations']['B3'];require(equal(b['signed_code_on'],final)and b['repeat_exact'],'exact full actual repeat')
 fin=measure(final);require(b['outcome']['A_all']==fin['A']and b['outcome']['B_all']==fin['B'],'exact final native outcome')
 bt=metrics(b['lessons']);br=metrics(refb['lessons']);require(b['ticks_matched']==([l['ticks']for l in b['lessons']]==[l['ticks']for l in refb['lessons']]),'independent matched B physical ticks')
 for arm in (b,refb):query_panel(arm['negative'],neg)
 result.update(B1=measure(b['evaluations']['B1']),B3=fin,reference_B1=measure(refb['evaluations']['B1']),reference_B3=measure(refb['evaluations']['B3']),raw_code_off=measure(b['raw_code_off']),signed_code_on=measure(b['signed_code_on']),repeat_exact=True,actual_B_ticks=bt['ticks'],B_ticks_matched=b['ticks_matched'],B_scored=bt['scored'],reference_B_scored=br['scored'],B_norm=bt['norm'],reference_B_norm=br['norm'],negative_correct=sum(z['correct']for z in b['negative'].values()),negative_count=len(b['negative']),reference_negative_correct=sum(z['correct']for z in refb['negative'].values()))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('reference',type=Path);p.add_argument('out',type=Path);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(a.source,a.reference,a.assets),indent=2)+'\n')
