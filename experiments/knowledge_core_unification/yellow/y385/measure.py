import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y383.diagnose import lanes
from .budget import possible,fence
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);m=d['capture']['manifest'];rr=d['capture']['arms']['factor']['read'];out={}
    for ss in ('initial_unshifted','trained_calibrated'):
        for cap in (3.,6.,12.):
            for upper in (.25,.5,1.):
                n={k:0 for k in ('rows','eligible','on','off','off_can_on','on_can_off','desired_needs_on','desired_needs_off','desired_needs_on_possible','desired_needs_off_possible','optimistic_top_budget_feasible','optimistic_desired_exact_feasible')}
                for r in rr:
                    if r['snapshot']!=ss or r['mode']!='keyed':continue
                    z=r['rows'][r['first']];a=lanes(z)
                    for cid in z['active']:
                        g=a['margin'][cid];e=a['eligible'][cid];sp=a['spikes'][cid]>0;desired=np.zeros(128,bool);desired[r['drive'][cid]]=True
                        n['rows']+=1;n['eligible']+=int(e.sum());n['on']+=int(sp.sum());n['off']+=int((e&~sp).sum())
                        can_on,can_off=possible(g,e,cap=cap,slope_upper=upper)
                        n['off_can_on']+=int((e&~sp&can_on).sum());n['on_can_off']+=int((sp&can_off).sum())
                        need_on=desired&e&~sp;need_off=~desired&e&sp
                        n['desired_needs_on']+=int(need_on.sum());n['desired_needs_off']+=int(need_off.sum());n['desired_needs_on_possible']+=int((need_on&can_on).sum());n['desired_needs_off_possible']+=int((need_off&can_off).sum())
                        # Keep exact original spike count, rank by local basal only
                        eligible=np.flatnonzero(e);order=eligible[np.lexsort((eligible,-a['basal'][cid][eligible]))]
                        top=np.zeros(128,bool);top[order[:int(sp.sum())]]=True
                        k=np.full(128,upper)
                        n['optimistic_top_budget_feasible']+=int(fence(g,k,e,top,cap=cap) is not None)
                        n['optimistic_desired_exact_feasible']+=int(fence(g,k,e,desired&e,cap=cap) is not None)
                out[f'{ss}/cap{cap}/slope{upper}']=n
    return dict(seed=m['seed'],raw_sha256=sha,source='Y382 actual archived first current events',new_physical_ticks=0,local_slope_not_captured=True,conditional=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
