import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .wave21_native_revision import prepare
from .wave22_verified_transport import compile_bank,VerifiedTransport
from .authority import issued
from ..blue_wave18_ca3_source_gate.gate import require

def audit(seed,assets):
    rows,stages,prov=prepare(seed,assets);banks=[];trans=[]
    for s in stages:
        q=s['lens'];b=compile_bank(s['source'],s['lease'],q.compiler,beta=.7);banks.append(b)
        trans.append(VerifiedTransport(s['source'],s['lease'],q.compiler,q.enc,q.dec,b))
    parity=[]
    for n,(s,t)in enumerate(zip(stages,trans,strict=True)):
        parity.append(sum(np.array_equal(s['lens'][r['prompt']][0],t[r['prompt']][0])for r in rows))
    refusals=[]
    for label,fn in (
      ('old_bank_current_source',lambda:VerifiedTransport(stages[1]['source'],stages[1]['lease'],stages[1]['lens'].compiler,trans[1].enc,trans[1].dec,banks[0])),
      ('forged_bank_same_data',lambda:VerifiedTransport(stages[0]['source'],stages[0]['lease'],stages[0]['lens'].compiler,trans[0].enc,trans[0].dec,replace(banks[0]))),
      ('old_lexical_current_lease',lambda:compile_bank(stages[1]['source'],stages[1]['lease'],stages[0]['lens'].compiler,beta=.7)),
      ('old_lease_current_source',lambda:compile_bank(stages[1]['source'],stages[0]['lease'],stages[1]['lens'].compiler,beta=.7))):
        try:fn();refusals.append((label,False))
        except ValueError:refusals.append((label,True))
    # Tampering/wrong authority must fail *after* initialization as well.
    trans[0].bank=banks[1];refusals.append(('mutated_live_bank',rows[0]['prompt']not in trans[0]))
    trans[0].bank=banks[0];trans[0].lease=stages[1]['lease'];refusals.append(('mutated_live_lease',rows[0]['prompt']not in trans[0]))
    require(parity==[54,54,54]and all(x[1]for x in refusals),'full exact parity and fail-closed')
    return dict(seed=seed,parity=parity,refusals=refusals,pins=[b.digest()for b in banks],native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(seed,a.assets)for seed in (11303,11317)];a.out.write_text(json.dumps(res,indent=2));print([(x['seed'],x['parity'])for x in res])
