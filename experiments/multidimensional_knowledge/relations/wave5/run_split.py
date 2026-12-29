import argparse,json,resource,time
from pathlib import Path
from chart_partition import evaluate_split
from run_wave5 import SEEDS
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();t=time.monotonic()
 r=[evaluate_split(s)for s in SEEDS];Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
 print('wall',time.monotonic()-t,'peakKiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main()
