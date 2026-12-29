import argparse,json
from pathlib import Path
from diagnose_path import diag
from linear_feasibility import evaluate
def main():
 p=argparse.ArgumentParser();p.add_argument('--event-rows',type=Path,required=True);p.add_argument('--path',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out={}
 for name,directory,kind in [('scope_only',a.event_rows,'event'),('event_geometry',a.event_rows,'event'),('static',a.path,'path'),('position',a.path,'path')]:
  path=directory/(name+'.jsonl.gz')
  x=diag(path,kind);l=evaluate(path,'event')
  out[name]={'geometry':x,'linear':l}
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 for name,x in out.items():print(name,x['geometry']['paired']['median_cosine'],x['geometry']['detached_train_only_nearest_read']['status'],x['linear']['delta_frobenius'],x['linear']['held']['actual_first_correct'],x['linear']['held']['hypothetical_first_correct'])
if __name__=='__main__':main()
