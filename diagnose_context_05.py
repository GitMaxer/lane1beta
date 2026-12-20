"""Matched-state diagnostic: same two-token context, six candidate current tokens.
Cold restore for each context/branch; not continuous organism or natural prediction.
Input amplitude 1/4 predeclared as an engineering intervention, not production.
"""
import argparse,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics


def run(seed,assets):
    data=json.loads((ROOT/'results/corpus_05.json').read_text());ids=data['target_ids'];enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
    contexts={};seen=set()
    for phase in ('train','test'):
        contexts[phase]=[]
        for r in data['rows'][phase]:
            x=tuple(r['ids'][:2])
            if x in seen:continue
            seen.add(x);contexts[phase].append(x)
            if len(contexts[phase])==6:break
        assert len(contexts[phase])==6
    vectors={tid:F.normalize(enc.project_token_to_cortex(tid),dim=0) for tid in set(ids+[i for rs in contexts.values() for r in rs for i in r])}
    outrows=[]
    for scale in (1.,4.):
        c=reduced(seed,3,64);c.learning_enabled=False;initial=c.export_runtime_state();records=[];rollback=0;physical=0
        def present(tid):
            nonlocal physical
            out=c.life.present(c,vectors[tid]*scale,plastic_override=False);physical+=len(out.zone_event_frames)
            return [(int(f.tick_id),f.spikes_by_zone.detach().cpu().numpy()[:,0].copy(),f.chemistry.zone_state.detach().cpu().numpy().copy(),f.mesh_activity.detach().cpu().numpy()[0].copy()) for f in out.zone_event_frames]
        for phase,rs in contexts.items():
            for i,ctx in enumerate(rs):
                c.load_runtime_state(initial,remove_missing_attributes=True)
                pref=present(ctx[0])+present(ctx[1]);branch=c.export_runtime_state()
                for y,tid in enumerate(ids):
                    c.load_runtime_state(branch,remove_missing_attributes=True)
                    assert not differences(branch,c.export_runtime_state());rollback+=1
                    tail=present(tid);full=pref+tail
                    t=np.array([r[0] for r in tail]);f={'host':np.stack([r[3] for r in tail]),'zones':np.stack([r[1].reshape(-1) for r in tail])}
                    for name,weight in [('fixed',1.35),('max_gain',3.)]:
                        m=ShadowMesh(Config(zones=3,sources_per_zone=64,populations=64),[Edge(z*64+j,j,weight) for z in range(3) for j in range(64)],stream_ids=('org',),start_tick=1)
                        stream=[m.step(sp[:,None,:],local_actuation_from_host(SimpleNamespace(tick_id=tick,zone_state=zs)),stream_ids=('org',)).activity[0] for tick,sp,zs,_ in full];f[name]=np.stack(stream[-4:])
                    records.append(dict(phase=phase,context=i,target=y,ticks=t,**f))
        results={};tr=[i for i,r in enumerate(records) if r['phase']=='train'];te=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in tr];ye=[y[i] for i in te]
        for mode in ('host','zones','fixed','max_gain'):
            probe=TemporalProbe(records[0][mode].shape[1],ids,seed=seed+19);x=torch.stack([probe.features(r[mode],r['ticks'],binary=mode!='host') for r in records]);w=fit_linear(x[tr],yt,len(ids));res=dict(train=metrics(x[tr]@w,yt),test=metrics(x[te]@w,ye))
            res['test']['silent_windows']=sum(not np.any(records[i][mode]) for i in te)
            res['test']['distinct_patterns_per_context']=[len({records[i][mode].tobytes() for i in te if records[i]['context']==j}) for j in range(6)]
            results[mode]=res
        outrows.append(dict(seed=seed,scale=scale,physical_ticks=physical,rollbacks=rollback,results=results));print('MATCHED',seed,scale,{k:round(v['test']['accuracy'],3) for k,v in results.items()},flush=True)
    return outrows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[211,307,401]);a=p.parse_args();torch.set_num_threads(1);rows=[]
    for seed in a.seeds:rows.extend(run(seed,a.assets))
    (ROOT/'results/matched_05.json').write_text(json.dumps(dict(runs=rows,notes='Counterfactual endings, cold state, same history for all six alternatives. Input scaling diagnostic only.'),indent=2,allow_nan=False))
