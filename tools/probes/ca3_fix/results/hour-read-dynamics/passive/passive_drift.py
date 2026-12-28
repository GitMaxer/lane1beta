"""Read-only attribution from actual published native receipt vectors; no new model run."""
import json,sys,collections,statistics,math
from pathlib import Path
import numpy as np
rs=[json.loads(l)for l in Path(sys.argv[1]).read_text().splitlines()]
pre={x['case']:x['row']for x in rs if x['stage']=='free'and x['label']=='after_A360'}
blocks={'afferent':[0,64],'history':[64,128],'binding':[128,384],'projected_population':[384,512],'rate':[512,516]}
out={}
for arm in ('teacher-only','teacher+native-train-read'):
 out[arm]={}
 for dose in (120,240,360):
  rows=[x for x in rs if x['stage']=='free'and x['arm']==arm and x['label']==f'after_B{dose}']
  a=[]
  for x in rows:
   b=x['row'];p=pre[x['case']];pd=p['distributions'][0];bd=b['distributions'][0]
   g={'case':x['case'],'family':b['family'],'available':bd['eventful'],'exact':b['exact_eos'],'raw_query_equal':p['prep'][0]['raw']['sha']==b['prep'][0]['raw']['sha'],'chosen_query_equal':p['prep'][0]['chosen']['sha']==b['prep'][0]['chosen']['sha'],'first_query_equal':pd['query_sha']==bd['query_sha'],'pole_ids_equal':p['prep'][0]['selected_ids']==b['prep'][0]['selected_ids'],'pole_vector_equal':[v['sha']for v in p['prep'][0]['poles']]==[v['sha']for v in b['prep'][0]['poles']]}
   if pd['eventful']and bd['eventful']:
    f=np.array(pd['read']['values'],dtype=np.float64);h=np.array(bd['read']['values'],dtype=np.float64);assert f.shape==h.shape==(516,)
    diff=(h-f)**2;ss=float(diff.sum());g['squared_delta']=ss;g['block_change_fraction']={k:float(diff[i:j].sum()/ss)if ss else 0 for k,(i,j)in blocks.items()}
    g['cortical_spike_counts_pre']=[v['cortical']for v in pd['visible_frames']];g['cortical_spike_counts_post']=[v['cortical']for v in bd['visible_frames']]
    g['zonal_winner_counts_pre']=[v['zonal']for v in pd['visible_frames']];g['zonal_winner_counts_post']=[v['zonal']for v in bd['visible_frames']]
    g['mesh_sha_equal_same_window']=[v['mesh_sha']for v in pd['visible_frames']]==[v['mesh_sha']for v in bd['visible_frames']]
   a.append(g)
  out[arm][str(dose)]=a
print(json.dumps(out,indent=2,allow_nan=False))
