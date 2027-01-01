"""Fixed robust committee calibration on original Y508 trained FIT/CAL only."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import load,TRAINED
from experiments.knowledge_core_unification.yellow.y508.availability_train import learned_panel,meta
from experiments.knowledge_core_unification.yellow.y519.committee import member,make,evaluate,summary,VIEWS,METHODS,PAD,SPREAD

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--original-seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.original_seal.read_bytes();s=json.loads(raw);assert s['regime']=='trained';allf=[load(a.directory/f'{seed}.json') for seed in TRAINED[:6]];allc=[load(a.directory/f'{seed}.json') for seed in TRAINED[6:9]];f=[p for p in allf if p['admitted']];c=[p for p in allc if p['admitted']];assert [p['owner'] for p in f]==[p['owner'] for p in s['fit_all'] if p['admitted']] and [p['owner'] for p in c]==[p['owner'] for p in s['cal_all'] if p['admitted']];ff=[learned_panel(x,'union') for x in f];cc=[learned_panel(x,'union') for x in c]
 ms={view:[member(ff,cc,view,p['owner']) for p in ff] for view in VIEWS};single=member(ff,cc,'phys',None);methods=dict(single_phys_margin=[single],loo_phys_min=ms['phys'],loo_phys_robust=ms['phys'],loo_multiview_robust=[m for v in VIEWS for m in ms[v]])
 out=dict(scope='new owner robust pre-only committee, original trained FIT/CAL only, no old HELD read; fixed future HELD IDs',original_seal_sha=sha256(raw).hexdigest(),fit_all=list(map(meta,allf)),cal_all=list(map(meta,allc)),held_ids=[28191,28193,28195,28197,28199],fixed=dict(pad=PAD,spread_penalty=SPREAD,methods=METHODS,cal_requirement='zero false and unknown, all9 restored CAL episodes both zones>=2'),models={},controls=dict(history=s['models']['union']['history']['model'],union_phys=s['models']['union']['phys']['model'],stock_phys=s['models']['stock_event']['phys']['model'],reach_phys=s['models']['reachable']['phys']['model']))
 for name,mm in methods.items():
  q=make(name,mm);r=evaluate(q,c,diagnostic=True);admit=all(m.bound is not None for m in mm) and all(z['fp']==0 and z['unknown']==0 and z['both2']==len(z['episodes']) for z in r);q=make(name,mm,admitted=admit);out['models'][name]=dict(committee=asdict(q),cal=r,summary=summary(r));print(name,admit,summary(r),flush=True)
 out['status']='sealed';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
