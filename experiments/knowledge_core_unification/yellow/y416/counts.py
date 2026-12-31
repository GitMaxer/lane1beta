"""Same-total count-only confound audit on independent source calibration cohorts."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y415.joint import representation,winner
from ..y399.phase import MODES
LANES=('spike_counts','current_zone_counts','mesh_current','spikes','phase_mesh','phase_spikes')
def evaluate(raw,name,pin):
 if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('external pin')
 c=json.loads(raw)['capture'];a=c['arms']['factor'];s=a['probe_subjects'];p={(r['source'],r['mode']):r for r in a['prototypes']};h={(r['source'],r['mode']):r for r in a['read']};assert set(p)==set(h)=={(k,m) for k in s for m in MODES}
 # Each source's counts must be **identical** across calibrated arms,
 # not just same aggregate. Otherwise it is not the stated matched-dose design.
 for k in s:
    ref=representation(h[k,'cal_keyed']['rows'],'spike_counts')
    for m in ('cal_sham','cal_wrong','cal_zero'):np.testing.assert_array_equal(ref,representation(h[k,m]['rows'],'spike_counts'))
 out={}
 for lane in LANES:
    pvec={fam:{k:representation(p[k,fam]['rows'],lane) for k in s} for fam in ('keyed','cal_keyed')};out[lane]={}
    for m in MODES:
        fam='cal_keyed' if m.startswith('cal_') else 'keyed';v={k:winner(representation(h[k,m]['rows'],lane),pvec[fam]) for k in s};out[lane][m]=dict(attempts=len(s),correct=sum(k==x for k,x in v.items()),abstained=sum(x is None for x in v.values()),by_source=v)
 # If all exact schedules are matched, count-only scores cannot distinguish
 # the keyed direction from any alternate direction. This is a hard check.
 for m in ('cal_sham','cal_wrong','cal_zero'):assert out['spike_counts'][m]==out['spike_counts']['cal_keyed']
 return dict(name=name,seed=c['manifest']['seed'],new_physical_ticks=0,modes=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
