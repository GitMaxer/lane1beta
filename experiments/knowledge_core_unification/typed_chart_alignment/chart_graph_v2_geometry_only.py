"""Replay V2's original fixed geometry-only panel after writer gate abstained."""
import hashlib,json
from chart_graph_v2 import SEEDS,make_graph,route_report
def main():
 h=hashlib.sha256();a=[]
 for seed in SEEDS:
  for k in ('stable','conflict','drift','revoke','shuffle'):
   _,R,g,es,hld,pr=make_graph(seed,k);t=g.solve('tree');v=g.solve('sync')
   z=dict(seed=seed,world=k,edges=[dict(u=e.u,v=e.v,mean=e.mean,minimum=e.minimum,qualified=e.qualified,fit_sha=e.fit_sha,cal_sha=e.cal_sha,map_sha=e.map_sha,pin=e.source_pin)for e in es],held=hld,probes=pr,tree=route_report(g,t,R,seed),sync=route_report(g,v,R,seed))
   h.update((json.dumps(dict(kind='geometry',**z),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode());a.append(z)
 print(json.dumps(dict(geometry=a,raw_sha256=h.hexdigest(),writer_executed=False),sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
