"""Actual Y558/Y560 archive audit of exactly observed aggregate Mesh tags.
No native topology inference, direct feedback edge labels, causal effects
or edge temperature calibration from post-competition frame alone.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack,digest
SEEDS=(28341,28343,28347)
def require(x,m):
 if not x:raise ValueError(m)
def blank():return dict(frames=0,population_slots=0,zonal_selected=0,recurrent_selected_unresolved=0,silent=0,own_zone_events=0,observed_coactive_pairs=0,zone_targets_archived=0,recurrent_targets_archived=0,raw_edge_products_archived=0,prior_population_state_archived=0,raw_connector_reads_archived=0,connector_outputs_archived=0,recurrent_telemetry_archived=0,unique_actual_mesh_edge_receipts=0,exact_feedback_edge_transport_receipts=0)
def audit(path,stage):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];require(seed in SEEDS and doc['status']=='complete' and doc['top_k']==2,'fixed actual owner archive')
 ct=blank();sp=blank();warm=blank();neutral=blank();distinct=set();spec_distinct=set();per_mode={};raw_keys=set()
 def frame(f,counts,seen):
  a=f['active'];s=unpack(f['spikes']);v=unpack(f['mesh']);src=unpack(f['source']);raw_keys.update(f)
  require(type(f['tick']) is int and len(a)==len(set(a)) and 1<=len(a)<=2 and all(type(z) is int and 0<=z<4 for z in a) and s.shape==(4,1,128) and np.all((s==0)|(s==1)) and v.shape==src.shape==(1,128) and np.issubdtype(src.dtype,np.signedinteger) and np.isfinite(v).all() and np.all((v>=0)&(v<=2)) and np.all((src>=-2)&(src<4)),'actual native aggregate frame')
  require(np.array_equal(v==0,src==-1),'actual final source silence tag')
  for z in range(4):
   if z not in a:require(not np.any(s[z]),'native inactive current zone has no spikes')
   selected=src[0]==z
   if selected.any():
    require(z in a and np.any(s[z]),'actual aggregate zonal winner has native current source spike')
    counts['own_zone_events']+=1
    seen.update((z,int(i)) for i in np.flatnonzero(selected))
  counts['frames']+=1;counts['population_slots']+=src.size;counts['zonal_selected']+=int(np.sum(src>=0));counts['recurrent_selected_unresolved']+=int(np.sum(src==-2));counts['silent']+=int(np.sum(src==-1))
  counts['observed_coactive_pairs']+=sum(bool(np.any(s[x]) and np.any(s[y])) for x,y in combinations(a,2))
  for k,key in [('zone_targets_archived','zone_targets'),('recurrent_targets_archived','recurrent_targets'),('raw_edge_products_archived','zonal_raw_products'),('prior_population_state_archived','prior_population_state'),('raw_connector_reads_archived','connector_reads'),('connector_outputs_archived','connector_outputs'),('recurrent_telemetry_archived','recurrent_telemetry')]:
   counts[k]+=int(key in f and f[key] is not None)
  # A final_source tag does not identify a sending cell or edge slot.
  require(not any(k in f for k in ('zone_targets','recurrent_targets','zonal_raw_products','connector_reads','connector_outputs')),'new edge-level archive schema needs independent edge audit, do not silently ignore')
 for f in doc['warmup']:frame(f,warm,set())
 for s in doc['sources']:
  for mode,r in s['arms'].items():
   m=per_mode.setdefault(mode,blank())
   prev=None
   for x in r['records']:
    f=x['receipt']['frame'];require(prev is None or f['tick']==prev+1,'actual within-arm current clock contiguous');prev=f['tick'];frame(f,ct,distinct);frame(f,m,set())
    frame(x['shadow']['raw']['receipt']['frame'],sp,spec_distinct)
    for c in x['candidates']:frame(c['raw']['receipt']['frame'],sp,spec_distinct)
  if 'stock_control' in s:
   for f in s['stock_control']['frames']:frame(f,neutral,set())
 require(sp['frames']==doc['preview_ticks'],'all actual speculative frame counts separate')
 require(ct['frames']+warm['frames']+neutral['frames']+doc['training_ticks']==doc['physical_ticks'],'all actual committed arm/warm/control counts, training frames not archived')
 return dict(stage=stage,seed=seed,archive_sha=sha256(raw).hexdigest(),actual_arm_counts=ct,per_mode=per_mode,speculative_counts=sp,warmup_counts=warm,neutral_control_counts=neutral,training_ticks_without_frame=doc['training_ticks'],distinct_observed_zone_to_mesh_population_tags=len(distinct),distinct_speculative_zone_to_mesh_population_tags=len(spec_distinct),frame_keys=sorted(raw_keys),exact_directed_edge_provenance='absent',edge_temperature_status='calibration_refusal_no_actual_per_edge_transport_labels',physical_authority=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--y558',type=Path,required=True);p.add_argument('--y560',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(directory/f'{s}.json',stage) for stage,directory in [('Y558',a.y558),('Y560',a.y560)] for s in SEEDS]
 totals={}
 for stage in ('Y558','Y560'):
  gg=[r for r in rows if r['stage']==stage];totals[stage]={k:{j:sum(r[k][j] for r in gg) for j in blank()} for k in ('actual_arm_counts','speculative_counts','warmup_counts','neutral_control_counts')};totals[stage]['distinct_aggregate_tags_owner_sum']=sum(r['distinct_observed_zone_to_mesh_population_tags'] for r in gg)
 out=dict(added_native_ticks=0,totals=totals,archives=rows,verified_individual_mesh_edge_receipts=0,verified_intercolumn_transport_receipts=0,qualification='aggregate final source tags only; actual directed edge receipt absent, no CAL temperature')
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps(totals))
if __name__=='__main__':main()
