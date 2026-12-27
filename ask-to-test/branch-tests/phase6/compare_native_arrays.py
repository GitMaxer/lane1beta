"""Compare paired native array captures on one host. No inferred parity."""
import argparse,json,pathlib,numpy as np
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=71);p.add_argument('--device',default='cuda');a=p.parse_args()
files={x.stem.split(f'phase6-native-{a.seed}-{a.device}-',1)[-1]:x for x in pathlib.Path('/tmp').glob(f'phase6-native-{a.seed}-{a.device}-*.npz')};arms={k:np.load(v) for k,v in files.items()};out={}
for base,target in [('main_stock','candidate_stock'),('candidate_stock','dense'),('candidate_stock','sparse'),('sparse','sparse_telemetry'),('candidate_stock','pv01'),('candidate_stock','pv05'),('candidate_stock','pv15'),('candidate_stock','pv3')]:
 if base not in arms or target not in arms:out[f'{base}_vs_{target}']={'missing':[x for x in (base,target) if x not in arms]};continue
 x,y=arms[base],arms[target];r={}
 for k in ('raster','mesh','features','scores','routes','pred','event'):
  aa,bb=x[k],y[k]; assert aa.shape==bb.shape
  r[k]={'shape':list(aa.shape),'different':int(np.count_nonzero(aa!=bb)),'elements':aa.size,'exact':bool(np.array_equal(aa,bb))}
  if np.issubdtype(aa.dtype,np.number):r[k]['max_abs_diff']=float(np.max(np.abs(aa.astype(np.float64)-bb.astype(np.float64))))
 r['joint_event_windows']=int(np.count_nonzero(x['event']&y['event']));r['joint_event_winner_flips']=int(np.count_nonzero((x['pred']!=y['pred'])&x['event']&y['event']));out[f'{base}_vs_{target}']=r
density={}
for arm,r in arms.items():
 flat=r['raster'].reshape(len(r['raster']),-1);probe=flat[:,::128];exact=(flat.sum(1)*50<=flat.shape[1]);sample=(probe.sum(1)*20<=probe.shape[1]);density[arm]={'ticks':len(flat),'below_sparse_density_limit':int(exact.sum()),'passes_density_and_sample_gate':int((exact&sample).sum()),'note':'density gates only, not proof of actual sparse implementation branch; other shape/weight/layout requirements apply'}
print(json.dumps({'seed':a.seed,'device':a.device,'arms':sorted(arms),'comparison':out,'sparse_density_diagnostic':density},indent=2,allow_nan=False))
