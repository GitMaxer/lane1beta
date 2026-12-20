"""Real host continuous capture on new corpus windows; no host learning or decoder."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced
from run_integration_06 import MODES
from ziwago.core.sdr import CompositionalVSABPEEncoder

def run(seed,assets,dwell):
    start=time.perf_counter();torch.set_num_threads(1)
    data=json.loads((ROOT/'results/corpus_07.json').read_text());old=json.loads((ROOT/'results/corpus_05.json').read_text())
    for name in ('vocab.json','merges.txt'):assert hashlib.sha256((assets/name).read_bytes()).hexdigest()==old['audit'][name]['sha256']
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
    c=reduced(seed,3,64);c.learning_enabled=False;c.life.cfg.ticks_per_token=dwell;MODES['center_fast_gain'].apply_fresh(c)
    rng=np.random.default_rng(seed+700);records=[];t=[];sp=[];chem=[];h=[]
    vectors={tid:F.normalize(enc.project_token_to_cortex(tid),dim=0) for phase in ('train','test') for r in data['rows'][phase] for tid in r['ids']}
    for phase in ('train','test'):
        for idx in rng.permutation(len(data['rows'][phase])):
            r=data['rows'][phase][idx];begin=len(t)
            for tid in r['ids']:
                result=c.life.present(c,vectors[tid],plastic_override=False)
                for f in result.zone_event_frames:
                    tick=int(f.tick_id);assert tick==len(t)+1==f.chemistry.tick_id
                    t.append(tick);sp.append(f.spikes_by_zone.detach().cpu().numpy()[:,0].copy());chem.append(f.chemistry.zone_state.detach().cpu().numpy().copy());h.append(f.mesh_activity.detach().cpu().numpy()[0].copy())
            assert len(t)-begin==3*dwell
            records.append(dict(phase=phase,idx=int(idx),target=r['target'],begin=begin,end=len(t),prefix_ids=r['ids'][:2]))
        print('CAPTURE',seed,phase,len(t),flush=True)
    s=dict(seed=seed,dwell=dwell,train_end=next(r['begin'] for r in records if r['phase']=='test'),ticks=len(t),seconds=time.perf_counter()-start)
    np.savez_compressed(ROOT/'results'/f'continuous07_{seed}.npz',metadata=np.array(json.dumps(dict(records=records,summary=s))),ticks=np.array(t),spikes=np.stack(sp),zone_state=np.stack(chem),host=np.stack(h));return s

def task(j):return run(*j)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[811,919,1013]);p.add_argument('--dwell',type=int,default=12);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(task,[(s,a.assets,a.dwell) for s in a.seeds]))
    (ROOT/'results/capture_07.json').write_text(json.dumps({'runs':r},indent=2))
