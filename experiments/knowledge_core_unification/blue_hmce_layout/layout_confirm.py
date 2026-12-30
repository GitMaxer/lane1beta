import argparse,json
from pathlib import Path
from layout_probe import run,NOISE
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 rows=[]
 for s in (5669,5683,5693):
  for n in (128,512):
   q=run(s,n)
   q['robust_selected_on_cal']=max(range(len(q['rows'])),key=lambda i:(min(q['rows'][i]['noise'][str(nz)]['cal']['score']for nz in NOISE),-i))
   rows.append(q)
 a.out.write_text(json.dumps(dict(detached=True,prospective_rule='maximize worst CAL composite',rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
