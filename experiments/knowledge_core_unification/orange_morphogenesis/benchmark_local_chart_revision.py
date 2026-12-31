"""M30 fresh matched numerical panels; source-local raw chart vs M22+M28.
Extra negative: new independent duplicate raw batch and mixed-effect alias.
"""
from pathlib import Path
import argparse,json
from .benchmark_orthogonal_revision import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (30101,30109,30121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.03,.12,.30):
                for cosine in (.88,.97):
                    r=run(seed,width,n,noise,cosine,include_local=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='controlled raw local independent chart vs orthogonal residual and prior source owner; fresh panels',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
