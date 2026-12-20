"""Evaluator-only phase/proxy diagnosis; no feedback into training or policy."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
def run():
    p=ROOT;data=json.loads((p/'causal_physical_36.json').read_text());out={}
    for r in data:
        seed=r['seed'];train=np.load(p/f'causal36_{seed}_train.npz');v={};out[str(seed)]={'calibration_proxy_correct':int((train['proxy']==train['states'][64:]).sum()),'calibration_n':48,'arms':v}
        for mode,arm in r['test'].items():
            a=np.load(p/f'causal36_{seed}_{mode}.npz');rows=arm['rows'];x=np.array([q['proxy'] for q in rows]);y=np.array([q['reward'] for q in rows]);opt=np.array([q['optimal'] for q in rows]);awake=np.array([q['awake'] for q in rows],bool);s=a['states'];phase=[]
            for b,e in zip(r['bounds'],r['bounds'][1:]):
                sl=slice(b,e);mask=awake[sl];phase.append(dict(n=e-b,proxy_correct=int((x[sl]==s[sl]).sum()),awake_n=int(mask.sum()),awake_reward=int(y[sl][mask].sum()),awake_optimal=int(opt[sl][mask].sum()),nonawake_n=int((~mask).sum()),nonawake_reward=int(y[sl][~mask].sum()),awake_proxy_correct=int((x[sl][mask]==s[sl][mask]).sum())))
            v[mode]=dict(phases=phase,probe_n=arm['probes'],events=arm['events'])
    (p/'physical_diagnostic_36.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
