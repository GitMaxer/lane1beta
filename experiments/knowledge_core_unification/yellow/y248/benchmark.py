import json
from pathlib import Path
from .test_revision import compare
def run():
    out=[]
    for seed in (21191,21193,21197):
        for width in (256,512):
            for n in (32,128):
                for count in (1,8,16):
                    out.append(compare(seed,width,n,count));print(seed,width,n,count,flush=True)
    return dict(scope='actual stock residual owner mutation and fresh synthetic validation; no native authority',panels=out)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
