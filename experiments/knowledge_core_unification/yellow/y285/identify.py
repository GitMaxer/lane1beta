import argparse,json
from pathlib import Path
from ..y280.receipts import paired
from .normalize import evaluate
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for path in a.paths:
        d=json.loads(path.read_text());rows,checks=paired(d);r=dict(seed=d['capture']['seed'],checks=checks,evaluation=evaluate(rows));res.append(r)
        print(r['seed'],checks,r['evaluation'].get('held_gate'),flush=True)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
