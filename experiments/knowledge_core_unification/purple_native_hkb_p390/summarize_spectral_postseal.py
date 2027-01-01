"""Physical comparator/mesh localization of unqualified triadic terminal states."""
import argparse,json
from pathlib import Path
from collections import Counter,defaultdict
def trajectory(r):return (r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
def physical_trajectory(r):
 return (r['actual'],r['eos'],r['finish'],r['score_trace'],[{k:w[k]for k in ('input_sha','physical_frames','event')}for w in r['window_trace']],r['physical_ticks'])
def summarize(d):
 assert d['qualification']is False and d['classes']==3 and d['physical_ticks']==sum(a['physical_ticks']for a in d['arms'])
 arms={};counts={};margins={}
 for arm in d['arms']:
  a=arm['arm'];assert arm['global_cortical_W_exact']and len(arm['results'])==27 and arm['physical_ticks']==sum(r['physical_ticks']for r in arm['results'])
  rs={r['source']:r for r in arm['results']};assert len(rs)==27;arms[a]=rs
  counts[a]=dict(correct=sum(r['correct']for r in rs.values()),content=sum(r['content_exact']for r in rs.values()),physical_ticks=arm['physical_ticks'],recovery_pulses=len(arm['pulses']),groups={g:dict(correct=sum(r['correct']for r in rs.values()if r['group']==g),finish=Counter(r['finish']for r in rs.values()if r['group']==g))for g in ('old','monitor','confirmation')})
  m=defaultdict(list);mr=arm['actual_margin_rows'];join=sum(x['frame_join']for x in mr)
  for x in mr:
   if x['frame_join']:m[x['source'],x['position']].append(x)
  onset=Counter();near=Counter();classes=Counter()
  for src,r in rs.items():
   xs=m[src,0]
   if not xs:classes['no_comparator_onset_record']+=1;continue
   eventless=not r['actual']and not r['eos']and r['finish']=='no_mesh_event'
   typ='no_onset_event'if eventless else 'other'
   near[typ+'_probes']+=1;near[typ+'_cells']+=sum(x['cells']for x in xs);near[typ+'_near2']+=sum(x['near2']for x in xs);near[typ+'_near5']+=sum(x['near5']for x in xs)
   near[typ+'_has_near5']+=any(x['near5']>0 for x in xs)
   if eventless:
    onset['missing_onset_probes']+=1
    emitted=sum(x['emitted']for x in xs);supra=sum(x['raw_supra']for x in xs);blocked=sum(x['refractory_blocked']for x in xs);other=sum(x['other_supra_suppressed']for x in xs)
    if emitted:classes['soma_emission_no_final_mesh_source']+=1
    elif supra==0:classes['no_soma_threshold_crossing']+=1
    elif blocked==supra:classes['all_supra_refractory_blocked']+=1
    elif blocked+other==supra:classes['supra_with_refractory_or_other_suppression']+=1
    else:classes['unclassified']+=1
    onset['raw_supra_cells']+=supra;onset['refractory_blocked_cells']+=blocked;onset['other_supra_suppressed']+=other;onset['emitted_cells']+=emitted;onset['raw_mesh_winners']+=sum(x['raw_mesh_winners']or 0 for x in xs);onset['final_mesh_winners']+=sum(x['final_mesh_winners']or 0 for x in xs)
  margins[a]=dict(comparator_records=len(mr),exact_frame_join=join,nonjoined=len(mr)-join,exact_pre_afferent=sum(x.get('exact_pre_afferent_sha')is not None for x in mr),onset=dict(onset), near=dict(near),first_bottleneck=dict(classes))
 controls={}
 if d['stock_exact']:
  assert arms.keys()=={'stock','cap2','cap2-sham'}
  st=arms['stock'];re=arms['cap2'];sh=arms['cap2-sham'];assert st.keys()==re.keys()==sh.keys()
  for a,v in [('cap2',re),('cap2-sham',sh)]:
   controls[a]=dict(prior_correct_retained=sum(st[k]['correct']and v[k]['correct']for k in st),prior_correct_lost=sum(st[k]['correct']and not v[k]['correct']for k in st),new_exact=sum(not st[k]['correct']and v[k]['correct']for k in st),exact_trajectory_including_policy_telemetry=sum(trajectory(st[k])==trajectory(v[k])for k in st),physical_trajectory_exact=sum(physical_trajectory(st[k])==physical_trajectory(v[k])for k in st),eventful_onset_rows=sum(bool(r['window_trace'])and r['window_trace'][0]['event']for r in st.values()),eventful_onset_physical_exact=sum(physical_trajectory(st[k])==physical_trajectory(v[k])for k in st if st[k]['window_trace']and st[k]['window_trace'][0]['event']),exact_first_input=sum(bool(st[k]['window_trace'])and bool(v[k]['window_trace'])and st[k]['window_trace'][0]['input_sha']==v[k]['window_trace'][0]['input_sha']for k in st))
  eq=[k for k in st if re[k]['physical_ticks']==sh[k]['physical_ticks']]
  extra=lambda r:sum(w.get('extra_windows',0)or 0 for w in r['window_trace'])
  matched_extra=[k for k in eq if extra(re[k])==extra(sh[k])>0]
  controls['cap_vs_sham']=dict(matched_total_ticks=len(eq),matched_wins=sum(re[k]['correct']and not sh[k]['correct']for k in eq),matched_reverse=sum(sh[k]['correct']and not re[k]['correct']for k in eq),matched_nonzero_extra_windows=len(matched_extra),matched_extra_wins=sum(re[k]['correct']and not sh[k]['correct']for k in matched_extra),matched_extra_reverse=sum(sh[k]['correct']and not re[k]['correct']for k in matched_extra))
 return dict(scope='postseal same unqualified triadic states; never admission',seed=d['seed'],physical_ticks=d['physical_ticks'],stock_exact=d['stock_exact'],qualification=False,counts=counts,actual_margins=margins,controls=controls)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.receipt.read_text())),sort_keys=True,indent=2))
if __name__=='__main__':main()
