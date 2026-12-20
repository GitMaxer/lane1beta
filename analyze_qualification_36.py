"""Seed-level paired bootstrap and guard comparison; no tuning on held-out outcomes."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
def run():
    j=json.loads((ROOT/'causal_controlled_36.json').read_text());r=j['reverse'];d=np.array([sum(q['reward'] for q in a['test']['memory']['rows'])-sum(q['reward'] for q in a['test']['reset']['rows']) for a in r]);z=np.array([a['test']['memory']['phases'][2]['first24_reward']-a['test']['reset']['phases'][2]['first24_reward'] for a in r]);rng=np.random.default_rng(202636);idx=rng.integers(len(d),size=(10000,len(d)));s=json.loads((ROOT/'strict_causal_36.json').read_text());g={}
    for kind,rs in s.items():
        g[kind]={}
        for m in ['memory','guarded']:
            q=[a['test'][m] for a in rs];g[kind][m]={'reward':sum(sum(p['reward'] for p in a['phases']) for a in q),'probes':sum(a['probes'] for a in q),'acq':sum(sum(e['event']=='acquire' for e in a['events']) for a in q),'acq_B':sum(sum(e['event']=='acquire' and 80<=e['episode']<200 for e in a['events']) for a in q),'defer':sum(sum(e['event']=='defer' for e in a['events']) for a in q)}
    reuse=[next((e['episode']-200+1 for e in a['test']['memory']['events'] if e['episode']>=200 and e['slot']==0 and e['event']=='reuse'),None) for a in r];out=dict(reverse_bootstrap=dict(n_seeds=20,paired_total_gain_pp=float(d.mean()/320*100),ci_total_pp=np.quantile(d[idx].mean(1)/320*100,[.025,.975]).tolist(),paired_first24_gain_pp=float(z.mean()/24*100),ci_first24_pp=np.quantile(z[idx].mean(1)/24*100,[.025,.975]).tolist(),initial_slot_reuse_delay=reuse,initial_preserved=sum(a['test']['memory']['initial_preserved'] for a in r)),strict=g,strict_ticks=sum(a['ticks'] for rs in s.values() for a in rs),strict_world_calls=sum(96+2*a['bounds'][-1] for rs in s.values() for a in rs))
    (ROOT/'qualification_36.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
