"""Post-hoc physiology diagnosis; no parameter tuning on the test partition."""
import json
from pathlib import Path
import numpy as np
from ziwago.scco import AdaptiveMesh,AdaptiveConfig
from ziwago.scco.adaptive_runtime import Engram
from replay_integration_06 import CFG,wiring,act
from run_credit_08 import replay
ROOT=Path(__file__).resolve().parent

def run(row):
    p=ROOT/'results'/f"continuous08_{row['seed']}.npz"
    with np.load(p,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=m['records'];sp=z['spikes'];chem=z['zone_state'];ticks=z['ticks']
    net=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=11,level2=1,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25,hierarchy=False,grow=False),stream_ids=('org',),start_tick=1)
    for r in row['candidate_graph'][0]:
        k=tuple(r['pair']);net.banks[0]['contacts'][0][k]=Engram(r['slot'],k,r['weight'],r['stability'],r['utility'])
    f=replay(net,sp,chem,ticks);assert net.graph_digest()==row['results']['all_candidates']['digest']
    cut=records[row['fit']-1]['end'];end=s['train_end'];phases={}
    for label,a,b in [('fit',0,cut),('validation',cut,end),('test',end,len(ticks))]:
        x=f[a:b];c=chem[a:b];p=sp[a:b];release=c[:,:,0]/(1+(c[:,:,1]/.35)**2)
        phases[label]=dict(ticks=b-a,base_events=int(x[:,:52].sum()),base_active_frames=int(x[:,:52].any(1).sum()),sem_events=int(x[:,52:].sum()),sem_active_frames=int(x[:,52:].any(1).sum()),zone_events=int(p.sum()),mean_atp=float(c[:,:,0].mean()),mean_ado=float(c[:,:,1].mean()),mean_release=float(release.mean()),end_release=release[-1].tolist())
    assert phases['test']['sem_events']==row['results']['all_candidates']['test_events']
    return dict(seed=row['seed'],phases=phases)
if __name__=='__main__':
    rows=json.loads((ROOT/'results/corpus_credit_08.json').read_text())['runs'];r=[run(x) for x in rows];(ROOT/'results/diagnostics_08.json').write_text(json.dumps({'runs':r},indent=2));print(json.dumps(r,indent=2))
