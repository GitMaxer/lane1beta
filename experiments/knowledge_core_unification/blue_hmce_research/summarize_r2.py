import argparse,json
from pathlib import Path
from summarize import r2,aggregate_r2

def main():
 p=argparse.ArgumentParser();p.add_argument('--r2',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[r for root in a.r2 for r in r2(root)];a.out.write_text(json.dumps({'scope':'DETACHED synthetic, means over independent worlds not individual cases iid','world_rows':rows,'R2':aggregate_r2(rows)},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
