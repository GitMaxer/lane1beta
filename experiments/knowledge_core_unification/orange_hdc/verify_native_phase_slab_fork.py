"""Archived actual HDC86 exact common root, matched source schedule and dose gate."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH
from receipt_serialization import equal
from verify_native_map import inspect_query
def run(path,reference):
 raw=path.read_bytes();x=json.loads(raw);rr=reference.read_bytes();r=json.loads(rr)
 require(x['status']=='complete'and x['root_restored']and x['qualification']=='OBSERVED_FORK'and x['source_pins']==r['source_pins']==PINNED and x['reference_sha']==hashlib.sha256(rr).hexdigest()and x['root_sha']==r['root_sha'] and x['fork_root']==r['fork_root'],'exact completed original native owner')
 require(x['reference_A_exact']and all(equal(v,r['A_evaluations'][k])for k,v in x['A_evaluations'].items())and x['A_gate']['full'],'exact original common A receipts')
 require(set(x['B_arms'])=={'slab_only','phase_slab','sham_slab'},'all preregistered actual arms')
 def measure(values):
    require(set(values)==set(A+AH+B+BH),'full native fixed source panel');[inspect_query(v)for v in values.values()]
    return dict(A=sum(values[s]['correct']for s in A+AH),B=sum(values[s]['correct']for s in B+BH),A_train=sum(values[s]['correct']for s in A),A_held=sum(values[s]['correct']for s in AH),B_train=sum(values[s]['correct']for s in B),B_held=sum(values[s]['correct']for s in BH))
 out={}
 for k,a in x['B_arms'].items():
    require(a['root']==a['fork_restored']==x['fork_root'] and a['A_pre_exact'],'exact native matched fork owner')
    require([(l['wave'],l['sid'])for l in a['lessons']]==[(w,s)for w in range(1,4)for s in B],'matched actual B teacher source schedule')
    norm=sum(c['local']['certificate']['actual_norm']for l in a['lessons']for c in l['credit']if c.get('local')is not None);ticks=sum(l['ticks']for l in a['lessons'])
    require(abs(norm-a['applied_dose'])<1e-8 and ticks==a['actual_ticks'],'exact actual accumulated dose and physical ticks')
    z=measure(a['evaluations']['B3']);require(z['A']==a['outcome']['A_all']and z['B']==a['outcome']['B_all'],'independent strict actual B3')
    out[k]=dict(B1=measure(a['evaluations']['B1']),B3=z,dose=norm,ticks=ticks,negative_correct=sum(v['correct']for v in a['negative'].values()),negative_count=len(a['negative']))
    if k=='phase_slab':require(a['repeat_exact']and equal(a['repeat'],a['evaluations']['B3']),'exact actual same-owner phase repeat')
 ph=out['phase_slab'];sh=out['sham_slab'];rel=abs(ph['dose']-sh['dose'])/max(ph['dose'],sh['dose'],1e-30);match=rel<=.05 and ph['ticks']==sh['ticks'];require(match==x['dose_matched'],'exact preregistered common-dose gate')
 return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),arms=out,phase_sham_relative_dose=rel,dose_matched=match,original_reference_outcome=r['B_arms']['identity_context']['outcome'],root_restored=True)
if __name__=='__main__':Path(sys.argv[3]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2)+'\n')
