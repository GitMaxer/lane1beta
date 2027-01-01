import argparse,json
from pathlib import Path
from .certificate import evaluate

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for x in a.paths:
    name=f'{x.parent.name}/{x.name}';r.append(evaluate(x.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
