"""Compact actual paired timing-window receipts and boundaries."""
import argparse,hashlib,json
from pathlib import Path
def run(p):
 d=json.loads(p.read_text());r=d['result'];rows=[]
 for z in r['pairs']:
  v=z['pair'];x,y=z['raw'];assert x['cap']==0 and y['cap']==1
  assert v['complete0']==x['complete'] and v['complete1']==y['complete']
  assert v['decisions0']==x['decisions'] and v['decisions1']==y['decisions']
  assert sum(q['ticks'] for q in z['raw'])==v['ticks0']+v['ticks1']
  meta0=x['mesh_recovery'] or {};meta1=y['mesh_recovery'] or {};assert meta0.get('extra_windows_used',0)==0
  windows=v['actual_noevent_to_event_windows']
  v['true_extra_window_complete_rescue']=bool(not v['complete0'] and v['complete1'] and windows)
  # On matched prefixes, compare baseline physical elapsed ticks with the first
  # actual window before any cap1 extra dwell, not merely total after recovery.
  differences=[]
  for w in v['matched_until_output_divergence']:
   dw=w['dwell1'].get('recovery_windows',[])
   if dw and w['ticks0']!=dw[0]['actual_ticks']:
    differences.append(dict(pos=w['pos'],baseline_ticks=w['ticks0'],first_cap1_window_ticks=dw[0]['actual_ticks'],eventful_first=dw[0]['final_zonal_event']))
  v['first_window_tick_differences']=differences
  v['cap0_first_wrong_content_eventful']=bool(v['expected'] and v['decisions0'] and v['expected'][0]!=v['decisions0'][0] and x['rows'][0]['fresh'])
  # Preserve only actual observation IDs/fingerprints, not full tensor content.
  v['observed_positions']=[dict(cap=q['cap'],positions=[dict(pos=w['pos'],prefix=w['prefix'],fresh=w['fresh'],argmax=w['argmax'],rank=w['rank'],input_sha=w['input'],logit_sha=w['logit_sha'],features_sha=w['features_sha'],recovery_dwell=w['recovery_dwell']) for w in q['rows']]) for q in (x,y)]
  rows.append(v)
 assert r['probe_physical_ticks']==sum(q['ticks0']+q['ticks1'] for q in rows)
 return dict(seed=r['seed'],source_pin=d['source'],source_digest=d['runtime_source_sha256'],torch_version=d['torch_version'],raw_receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),acquisition_physical_ticks=r['acquisition_physical_ticks'],acquisition_SLL=r['acquisition_SLL'],probe_physical_ticks=r['probe_physical_ticks'],cap0_complete=sum(q['complete0'] for q in rows),cap1_complete=sum(q['complete1'] for q in rows),true_extra_window_complete_rescues=sum(q['true_extra_window_complete_rescue'] for q in rows),first_window_tick_difference_cases=sum(bool(q['first_window_tick_differences']) for q in rows),pairs=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=[run(p) for p in sorted(a.raw.glob('timing_*.json'))];fails=[dict(raw_sha=hashlib.sha256(p.read_bytes()).hexdigest(),name=p.name,error=p.read_text().splitlines()[-1]) for p in a.raw.glob('failed_*.txt')]
 doc=dict(experiment='exposed stock native recovery-window diagnostic, not independent holdout or new acquisition qualification',completed=len(rows),failures=fails,physical_ticks=sum(r['acquisition_physical_ticks']+r['probe_physical_ticks'] for r in rows),acquisition_SLL=sum(r['acquisition_SLL'] for r in rows),runs=rows)
 (a.out/'timing_summary.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print(json.dumps({k:v for k,v in doc.items() if k!='runs'},indent=2))
 for r in rows:print(r['seed'],'cap0/1 complete',r['cap0_complete'],r['cap1_complete'],'true extra rescue',r['true_extra_window_complete_rescues'],'first dwell difference cases',r['first_window_tick_difference_cases'],'probe ticks',r['probe_physical_ticks'])
