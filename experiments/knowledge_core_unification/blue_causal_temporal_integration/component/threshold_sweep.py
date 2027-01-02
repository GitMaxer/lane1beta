"""Predeclared shared tonic grid diagnostic, not native intervention/policy."""
from pathlib import Path
import argparse,json,torch,numpy as np
from component_apical import observed,FIT,CAL,HELD
import conserved_branch as branch
import conserved_delay as delay
TONES=(2.8,3.0,3.2,3.4,3.6,3.8,4.0,4.2,4.4)

def main(folder):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in (15401,15403,15407,15409):
        rows=[]
        for tone in TONES:
            # Equal fixed grid all candidates; no winner selection on HELD.
            # Do not count duplicate stock calls as independent evidence.
            rows.append(dict(tone=tone,fit_stock=branch.simulate(fit,seed,tone,'stock')[0],cal_stock=branch.simulate(cal,seed,tone,'stock')[0],held={str(k):{'branch':branch.panel(groups[k],seed,tone),'delay':delay.panel(groups[k],seed,tone)} for k in HELD}))
        out.append(dict(seed=seed,records=rows))
    return dict(scope='component-only tonic sweep; repeated source cases, diagnostic, no selection, original afferent amplitudes',tones=TONES,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder),indent=2,allow_nan=False))
