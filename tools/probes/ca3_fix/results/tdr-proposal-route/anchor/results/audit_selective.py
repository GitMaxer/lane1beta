"""Audit group-restored native panels and actual writer/TDR receipts."""
import json,sys,collections,statistics
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def read(p):
 if not p.exists():return []
 rows=[]
 for l in p.read_text().splitlines():
  try:rows.append(json.loads(l))
  except json.JSONDecodeError:pass
 return rows
def mean(a):return statistics.mean(a)if a else None
def rows_panel(rows):
 return {f:{'exact':sum(r['exact_eos'] for r in rows if r['family']==f),
  'onset_correct':sum(r['first_correct'] for r in rows if r['family']==f),
  'heldout':sum(r['exact_eos'] and r['split']=='heldout'for r in rows if r['family']==f),
  'available':sum(r['full_rank'][0]['eventful']for r in rows if r['family']==f),
  'all_decisions_eventful':sum(r['eventless_decisions']==0 for r in rows if r['family']==f),
  'per_color':{c:sum(r['exact_eos'] and r['case_id'].endswith('-'+c)for r in rows if r['family']==f)for c in sorted({r['case_id'].rsplit('-',1)[-1]for r in rows if r['family']==f})},
  'decisions':[{'case':r['case_id'],'output':r['decision_ids'],'exact':r['exact_eos'],'available':r['full_rank'][0]['eventful'],'rank':r['full_rank'][0]['rank'],'margin':r['full_rank'][0]['margin']}for r in rows if r['family']==f]}for f in ('A','B')}
def audit(tag):
 n=read(root/(tag+'-native.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 if not n:return {'status':'no native receipts'}
 assert n[0]['stage']=='start' and n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 last=n[-1]
 res={'seed':n[0]['seed'],'panel':n[0]['panel'],'status':last.get('status')if last['stage']=='summary'else 'partial','guard':(root/(tag+'.guard')).read_text(),'A_gate':next((x for x in n if x['stage']=='A_gate'),None),'arms':{}}
 pending=collections.defaultdict(list);valid={}
 for x in n:
  if x['stage']=='free':pending[x['arm'],x['label']].append(x['row'])
  elif x['stage']=='restore':
   key=(x['arm'],x['label']);rr=pending.pop(key)
   assert x['exact'] and len(rr)==x['n']==16 and len({r['case_id']for r in rr})==16
   valid[key]=rr
 res['free']=sum(len(v)for v in valid.values());res['eval_ticks']=sum(r['physical_ticks']for rows in valid.values()for r in rows)
 res['partial_free']=sum(len(v)for v in pending.values());res['panel_restores']=len(valid)
 tr=[v for v in n if v['stage']=='train'];res['train_ticks']=sum(v['ticks']for v in tr);res['updates']=sum(y['updated']for v in tr for y in v['credits'])
 res['terminal_restores']=[v['arm']for v in n if v['stage']=='arm_restore'and v['exact']]
 gates={v['arm']:v for v in n if v['stage']=='same_owner_gate'}
 acq=valid.get(('control','after_A360'),[])
 if acq:
  res['acquisition']=rows_panel(acq)
  for arm,g in gates.items():
   assert g['exact_raw']==16 and g['owner_exact'] and valid[arm,'preB_repeat']==acq and g['owner']==res['A_gate']['owner']
  for arm in res['terminal_restores']:
   assert next(v for v in n if v['stage']=='arm_restore'and v['arm']==arm)['owner']==res['A_gate']['owner']
 res['same_owner_gates']=list(gates)
 cue={(v['arm'],v['label'],v['case']):v for v in c if v['stage']=='cue_receipt'}
 sources=[v for v in c if v['stage']=='source_receipt']
 res['cue_receipts']={'n':len(cue),'unqualified':sum(not v['qualified']for v in cue.values())}
 res['source_receipts']={'n':len(sources),'unqualified':sum(not v['qualified']for v in sources)}
 res['dend_basis']=[v for v in c if v['stage']=='dend_basis']
 for (arm,lab),rr in valid.items():
  if not lab.startswith('after_B'):continue
  ar=res['arms'].setdefault(arm,{})
  dose=int(lab[7:]);wave=3+dose//120;panel=rows_panel(rr)
  d={'families':panel};ar[dose]=d
  d['gate']=panel['A']['exact']==8 and panel['B']['exact']>=6 and all(x['heldout']>=3 and x['available']==8 for x in panel.values()) and all(z>=2 for z in panel['B']['per_color'].values())
  qq=[v for v in c if v['stage']=='learn' and v['arm']==arm and v['wave']==wave];uu=[v for v in qq if v['updated']]
  d['mesh_W']={'n_scored':len(uu),'n_roles':len(qq),'delta_sum':sum(v['change']['applied']for v in uu),'skip_STOP':sum(v['change']['skip']for v in uu)}
  cross=[v for v in n if v['stage']=='cross'and v['arm']==arm and v['label']==lab];d['cross']={k:sum(v['status']==k for v in cross)for k in sorted({v['status']for v in cross})}
  drift=collections.defaultdict(list)
  for r in rr:
   if r['family']!='A':continue
   old=cue.get(('control','after_A360',r['case_id']));new=cue.get((arm,lab,r['case_id']))
   if not (old and new and old['qualified'] and new['qualified']):continue
   for k in old['sources']:
    ov=np.array(old['sources'][k]['values']);nv=np.array(new['sources'][k]['values'])
    drift[k].append(float(np.linalg.norm(ov-nv)))
   drift['mesh'].append(float(np.linalg.norm(np.array(old['mesh_state'])-np.array(new['mesh_state']))))
  d['old_A_cue_drift']={k:{'mean_l2':mean(v),'exact':sum(x==0 for x in v),'n':len(v)}for k,v in drift.items()}
  dw=[v for v in c if v['stage']=='dend_write' and v['arm']==arm and v['wave']==wave];d['dend_writer']={'n':len(dw),'native_n':sum(v['native_update']for v in dw),'bank_n':sum(v['bank_update']for v in dw)}
  if dw:
   d['dend_writer']['norm_sums']={k:{field:sum(v['changes'][k][field]for v in dw)for field in ('stock_delta','parallel','actual_delta','actual_parallel')}for k in dw[0]['changes']}
  ep=[v for v in c if v['stage']=='dend_endpoint'and v['arm']==arm and v['dose']==dose];d['dend_endpoint']=ep[0]if ep else None
  td=[v for v in c if v['stage']=='tdr_support'and v['arm']==arm and (v['wave']==wave or (v['case']and v['case'][0]==lab))]
  d['tdr']={'n':len(td),'qualified':sum(v['qualified']for v in td),'applied':sum(v['applied']for v in td)}
  gains=[v for v in c if v['stage']=='actual_gain' and v['arm']==arm]
  if gains:
   current=None;free_g=[];train_g=[]
   for v in gains:
    assert v['stock_qual'] and v['full_vocab']==50257 and v['actual_presented_sha']==v['transmitted_sha']
    if v['training']:
     if v['wave']==wave:train_g.append(v)
    else:
     if v['case'] is not None:current=v['case']
     if current and current[0]==lab:free_g.append(v)
   if free_g or train_g:
    allg=train_g+free_g;expected=sum(len(r['distributions'])for r in rr)
    d['gain']={'train_calls':len(train_g),'free_calls':len(free_g),'expected_free':expected,'free_qualified':len(free_g)==expected,'min_gain':min(v['g']for v in allg),'mean_gain':mean([v['g']for v in allg]),'max_gain':max(v['g']for v in allg),'actual_changed':sum(v['stock_sha']!=v['actual_sha']for v in allg),'mean_l2':mean([v['actual_delta']for v in allg])}
  actual=[v for v in c if v['stage']=='actual_proposal'and v['arm']==arm]
  if actual:
   current=None;free_proposals=[];trained=[]
   for v in actual:
    assert v['actual_readout_count']==len(v['selected']) and v['actual_output_vocab']==50257
    if v['omitted']:assert v['actual_tdr_count']==0 and v['actual_tdr_norm']==0
    if v['training']:
     if v['wave']==wave:trained.append(v)
    else:
     if v['case'] is not None:current=v['case']
     if current and current[0]==lab:free_proposals.append((current[1],v))
   if free_proposals or trained:
    expected=sum(len(r['distributions'])for r in rr)
    a=trained+[v for _,v in free_proposals]
    d['proposal']={'train_calls':len(trained),'free_calls':len(free_proposals),'expected_free':expected,'free_qualified':len(free_proposals)==expected,'selected_range':[min(v['actual_readout_count']for v in a),max(v['actual_readout_count']for v in a)],'omitted':sum(v['omitted']for v in a),'actual_zero':sum(v['actual_tdr_count']==0 and v['actual_tdr_norm']==0 for v in a),'full_vocab':sum(v['actual_output_vocab']==50257 for v in a)}
  off=[v for v in c if v['stage']=='true_tdr_off' and v['arm']==arm and (v['wave']==wave or (v['case'] and v['case'][0]==lab))]
  if off:
   assert all(v['zero'] and v['output_vocab']==50257 for v in off)
   free_off=[];current=None
   for v in c:
    if v['stage']!='true_tdr_off' or v['arm']!=arm or v['training']:continue
    if v['case'] is not None:current=v['case']
    if current and current[0]==lab:free_off.append((current[1],v))
   expected=sum(len(r['distributions'])for r in rr)
   d['true_off']={'train':sum(v['training']for v in off),'free_onset':sum(not v['training']for v in off),'all_free_positions':len(free_off),'expected_free_positions':expected,'all_free_zero':len(free_off)==expected and all(v['zero']and v['output_vocab']==50257 for _,v in free_off)}

  nt=[v for v in c if v['stage']=='neutral_context' and v['arm']==arm and (v['wave']==wave or (v['case'] and v['case'][0]==lab))]
  if nt:
   qualified=[]
   for v in nt:
    if not v['case'] or v['position']!=0:continue
    cu=cue.get((arm,v['case'][0],v['case'][1]))
    if cu:qualified.append(cu['sources']['readout_context']['sha']==(v['candidate_sha']if v['applied']else v['stock_sha']))
   d['neutral']={'n':len(nt),'applied':sum(v['applied']for v in nt),'actual_cue_parity':sum(qualified),'actual_cue_n':len(qualified),'active_positive_mean':mean([len(v['positive_selected'])for v in nt]),'unmodified_mean_l2':mean([v['difference']for v in nt])}
  bw=[v for v in c if v['stage']=='bank_write'and v['arm']==arm and v['wave']==wave]
  if bw:d['bank']={'n':len(bw),'accepted':sum(v['accepted']for v in bw),'separate_attempts':sum(v['separate']for v in bw),'separate_accepts':sum(v['separate']and v['accepted']for v in bw),'persistent_old_exact':sum(v['old_bank_persistent']for v in bw),'final_domains':bw[-1]['all_domains'],'final_used':bw[-1]['used']}
  observed=[v for v in c if v['stage']=='bank_read' and v['arm']==arm and v['case'][0]==lab]
  if observed:
   pre={v['case'][1]:v for v in c if v['stage']=='bank_read' and v['arm']=='control' and v['case'][0]=='after_A360'}
   qualified=[v for v in observed if v['qualified'] and v['case'][1] in pre and pre[v['case'][1]]['qualified']]
   d['bank_reads']={f:{'n':sum(v['case'][1].startswith('A-'+f)for v in qualified),'exact_key':sum(v['case'][1].startswith('A-'+f)and v['exact_key']for v in qualified),'route_changed':sum(v['case'][1].startswith('A-'+f)and v['route']!=pre[v['case'][1]]['route']for v in qualified),'bank_hash_changed':sum(v['case'][1].startswith('A-'+f)and v['route_bank_sha']!=pre[v['case'][1]]['route_bank_sha']for v in qualified)}for f in ('train','heldout')}

 rp=[v for v in n if v['stage']=='route_panel']
 if rp:
  res['route_panels']={}
  prior=valid.get(('bank-separate','after_B360'),[])
  previous={r['case_id']:r for r in prior}
  for x in rp:
   label='route_'+x['mode'];rows=valid['bank-separate',label];base=rows_panel(rows)
   anchor=x['mode']=='anchor'
   b=[v for v in c if (v['stage']=='bank_anchor' if anchor else v['stage']=='bank_blend'and v['mode']==x['mode'])]
   current=None;cases=collections.defaultdict(list)
   for v in b:
    if v['case'] is not None:current=v['case'][1]
    if current:cases[current].append(v)
   for r in rows:
    assert len(cases[r['case_id']])==len(r['distributions'])
   res['route_panels'][x['mode']]={'families':base,'calls':len(b),'actual_blends':sum(v['eligible']for v in b),'changed_score':sum(v['stock_sha']!=v['actual_sha']for v in b),'old_improvements':[r['case_id']for r in rows if r['family']=='A' and r['exact_eos'] and not previous[r['case_id']]['exact_eos']],'old_losses':[r['case_id']for r in rows if r['family']=='A' and not r['exact_eos'] and previous[r['case_id']]['exact_eos']],'new_improvements':[r['case_id']for r in rows if r['family']=='B' and r['exact_eos'] and not previous[r['case_id']]['exact_eos']],'new_losses':[r['case_id']for r in rows if r['family']=='B' and not r['exact_eos'] and previous[r['case_id']]['exact_eos']],'first_step':[({'case':k,'eligible':v[0]['eligible'],'pole':v[0]['pole'],'reason':v[0]['reason'],'stock_route':v[0]['stock_route'],'anchor_route':v[0]['anchor_route'],'stock_delta':v[0]['stock_delta']} if anchor else {'case':k,'eligible':v[0]['eligible'],'selected':v[0]['selected'],'cosines':v[0]['cosines'],'weights':v[0]['weights'],'stock_delta':v[0]['stock_delta']})for k,v in cases.items()]}
 if any(v['stage']=='target_step'for v in n):
  target=[v for v in n if v['stage']=='target_step']
  by=collections.defaultdict(list)
  for v in target:by[v['case']].append(v)
  complete=[v for rows in by.values()if len(rows)==7 and len({v['arm_name']for v in rows})==7 for v in rows]
  group=any(v['stage']=='target_step_restore'for v in n)
  res['target_step']={'rows':len(target),'complete_cases':len(complete)//7,'panel_restore':group,'ticks':sum(v['physical_ticks']for v in complete),'abstains':[v for v in n if v['stage']=='target_step_abstain'],'arms':{}}
  for name in sorted({v['arm_name']for v in complete}):
   a=[v for v in complete if v['arm_name']==name]
   res['target_step']['arms'][name]={f:{'n':sum(v['family']==f for v in a),'available':sum(v['family']==f and v['eventful']for v in a),'rank1':sum(v['family']==f and v['eventful'] and v['metric']['rank']==1 for v in a),'margin':mean([v['metric']['margin']for v in a if v['family']==f and v['eventful']]),'tdr_zero':sum(v['family']==f and v['context']['tdr_norm']==0.0 and v['context']['tdr_context_candidates']==0 for v in a)}for f in ('A','B')}
 return res
out={x:audit(x)for x in sys.argv[2:]}
print(json.dumps(out,indent=2,allow_nan=False))
