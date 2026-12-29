"""Detached follow-up, two source instruments and full valid two-role closure."""
import argparse,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,digest,thash,clock,encoded,source_vec,make_core,physical,scorer,orient,bank_case
from fixtures import FAMILIES,CALIBRATION,EVALUATION,active,passive
from witness import candidate_set,permutation_closure,dual_choose,choose,validate_receipt
from ziwago.organism.trainer_handoff import runtime_source_sha256

INSTRUMENTS={
'A':(('botanist','historian'),('plumber','electrician'),('postal worker','news reporter'),('football player','tennis coach'),('mountain guide','park ranger')),
'B':(('accountant','geologist'),('chef','gardener'),('security officer','shipping agent'),('university student','school principal'),('flight attendant','library assistant'))
}
def hash_vector(v):return thash(torch.tensor(v,dtype=torch.float32))
@torch.no_grad()
def stream(c,seed,fi,p,instrument,reverse):
    group=[]
    for wi,(a,b) in enumerate(INSTRUMENTS[instrument]):
        ids=encoded(c,passive(a,p,b))
        pulses=[source_vec(c,encoded(c,' '+s)) for s in ((b,a) if reverse else (a,b))]
        observed=[];frames=[]
        for x in pulses:
            y,f=physical(c,x);observed.append(y.tolist());frames.append(f)
        group.append(dict(event_id=f'{seed}:{fi}:{instrument}:{wi}',instrument=instrument,ids=ids,observed=observed,frames=frames))
    assert validate_receipt(group,hash_vector)
    return group
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[];captures=[];bank=[];ticks=0
    for seed in (73,74):
        core=make_core(a,seed);assert clock(core)==[0,0,0]
        for fi,(v,p) in enumerate(FAMILIES):
            groups={f'{inst}{rev}':stream(core,seed,fi,p,inst,rev) for inst in ('A','B') for rev in (0,1)}
            captures.append(dict(seed=seed,family=fi,groups=groups))
            for k in range(6):
                pairs=[(encoded(core,active(x,v,y)),encoded(core,passive(y,p,x) if i<k else passive(x,p,y))) for i,(x,y) in enumerate(CALIBRATION)]
                candidates=permutation_closure(candidate_set(pairs),pairs)
                score=lambda s,o:scorer(core,s,o)
                cases={
                  'both_clean':(groups['A0'],groups['B0']),
                  'A_reversed':(groups['A1'],groups['B0']),
                  'B_reversed':(groups['A0'],groups['B1']),
                  'both_reversed':(groups['A1'],groups['B1']),
                  'missing_B':(groups['A0'],groups['B0'][:3]),
                  'renamed_duplicates':(groups['A0'],[dict(groups['B0'][0],event_id=f'fake{i}') for i in range(5)]),
                  'tampered_observation':(groups['A0'],[dict(o,observed=o['observed'][::-1]) for o in groups['B0']]),
                  'reused_same_events':(groups['A0'],[dict(o,event_id=f'alt{i}',instrument='B') for i,o in enumerate(groups['A0'])]),
                }
                r=dict(seed=seed,family=fi,corrupted_train=k,candidates=candidates,decisions={})
                for variant,(x,y) in cases.items():
                    m,status,ra,rb=dual_choose(candidates,x,y,score,hash_vector)
                    r['decisions'][variant]=dict(orientation=orient(m,core,v,p),selected=m,status=status,source_A=ra,source_B=rb)
                    if k==5 and variant in ('both_clean','A_reversed','both_reversed'):
                        for h,(x0,y0) in enumerate(EVALUATION):
                            for kind,other,label in [('equivalent',passive(x0,p,y0),4077),('contrast',passive(y0,p,x0),7872)]:
                                b=bank_case(core,seed,m,(active(x0,v,y0),other),(4077,label))
                                bank.append(dict(seed=seed,family=fi,variant=variant,heldout=h,kind=kind,orientation=orient(m,core,v,p),**b))
                results.append(r)
            print(seed,v,'clock',clock(core),flush=True)
        assert clock(core)==[120,120,120] and int(core.spiking_language_loop.total_updates)==0
        ticks+=clock(core)[0]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,physical_ticks=ticks,sll_updates=0,plan_sha256=digest(Path(__file__).with_name('closure_plan.md').read_bytes()),captures=captures,calibrations=results,bank=bank),f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(results),len(bank),ticks,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
