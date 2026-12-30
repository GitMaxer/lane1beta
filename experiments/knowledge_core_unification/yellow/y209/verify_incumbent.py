"""Independent exact earlier Y208 current-state receipt comparison."""
import json
from pathlib import Path
p=Path(__file__).resolve().parents[1]
a=json.loads((p/"y208/actual.json").read_text());b=json.loads((p/"y209/actual.json").read_text());n=0
for x,y in zip(a,b):
 assert x["raw_sha256"]==y["raw_sha256"] and x["actual_chain_updates"]==y["actual_chain_updates"] and len(x["updates"])==len(y["updates"])
 for u,v in zip(x["updates"],y["updates"]):
  assert u["weight_before"]==v["weight_before"] and u["scalar_W_sha"]==v["scalar_W_sha"] and u["alternatives"]["pareto"]==v["alternatives"]["pareto"];n+=1
assert n==46
print("exact Y208 incumbent reproduction",n)
