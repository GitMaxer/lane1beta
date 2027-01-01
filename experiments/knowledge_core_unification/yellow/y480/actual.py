import json,time,sys,dataclasses,gc,argparse
from pathlib import Path
import numpy as np,torch
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y480.reduce import reduce,verify
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape'])

def audit(W,X,y,res):
 D=W.clone();D[:,list(res.columns)]=torch.from_numpy(res.candidate.copy());s=torch.stack([torch.from_numpy(row)@D for row in X]);tt=torch.tensor(y);own=s[torch.arange(len(X)),tt].clone();s[torch.arange(len(X)),tt]=-torch.inf;return ((own-s.max(1).values).numpy(),data_sha256(D))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('archives',type=Path,nargs='+');parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();torch.set_num_threads(1);out=[];paths=args.archives
 for p in paths:
  a=json.load(open(p));m=torch.load(p.with_suffix('.BC_local.pt'),weights_only=False,map_location='cpu');W=m['B'];assert data_sha256(W)==a['B_projector_sha'];cap=a['C_stock_cap'];del m;gc.collect()
  last=a['solves'][-1];panels=[('initial',a['panel']),('earned',last['post_candidate_panel'])];archive={r['x']['sha']:unpack(r['x']) for k,v in a['fit'].items() if k in ('A_initial','B_committed','C_prior') or k.startswith('C_repair') for r in v['rows']}
  for tag,pan in panels:
   assert pan['status']!='refused'; X=np.stack([archive[r['read_sha']] for r in pan['rows']]);y=np.array([r['target'] for r in pan['rows']]);pins={(r['source'],r['wording']):r['source_pin'] for r in a['manifest']};lineage=tuple(json.dumps(dict(r,source_pin=pins[(r['source'],r['wording'])]),sort_keys=True) for r in pan['rows']); assert len(set(lineage))==len(lineage);base=solve(W.numpy(),X,y,cap=cap,qualified=True,audit_mode='cached');assert base.status=='fit_only_candidate';marg,sh=audit(W,X,y,base);assert min(marg)>=.02
   for mode,loss in [('exact',0.),('bounded',1e-6)]:
    start=time.perf_counter();red=reduce(W.numpy(),X,y,lineage=lineage,cap=cap,max_approx_loss=loss,qualified=True,mode='duplicates' if mode=='duplicates' else 'hull');assert verify(W.numpy(),X,y,red,lineage=lineage,cap=cap);prep=time.perf_counter()-start;idx=list(red.kept);r=solve(W.numpy(),X[idx],y[idx],cap=cap,qualified=True,guard=red.guard,audit_mode='cached');info=dict(seed=a['seed'],panel=tag,mode=mode,rows=len(X),remaining=len(idx),removed=len(X)-len(idx),lineage_sha=sha256('\n'.join(lineage).encode()).hexdigest(),reduction=dataclasses.asdict(red),base_norm=base.norm,base_time=base.seconds,base_updates=base.updates,base_sweeps=base.sweeps,base_min_margin=float(min(marg)),base_sha=sh,reduction_seconds=prep,solve_seconds=r.seconds,solve_status=r.status,solve_norm=r.norm,solve_lower=r.lower,solve_updates=r.updates,solve_sweeps=r.sweeps)
    if r.status=='fit_only_candidate':
     mm,sha=audit(W,X,y,r);info.update(original_vocab_min_margin=float(min(mm)),removed_min_margin=float(min(mm[[c.omitted for c in red.certificates]])) if red.certificates else None,full_audit_sha=sha,full_original_margin_pass=bool(min(mm)>=.02),same_candidate_sha=sha==sh)
     if min(mm)<.02:info['solve_status']='refused_full_original_audit'
    out.append(info);print(a['seed'],tag,mode,len(X),'->',len(idx),'prep',round(prep,3),'solve',round(r.seconds,3),'base',round(base.seconds,3),info['solve_status'],info.get('original_vocab_min_margin'),flush=True)
   args.out.write_text(json.dumps(out,indent=2));del X,base,r;gc.collect()
  del W;gc.collect()
if __name__=='__main__':main()
