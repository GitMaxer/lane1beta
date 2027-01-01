"""Independent actual Y211/Y212 matched clone and certificate comparison."""
import json
from pathlib import Path
p=Path(__file__).resolve().parents[1];a=json.loads((p/"y211/actual.json").read_text());b=json.loads((p/"y212/actual.json").read_text());n=0
for x,y in zip(a,b):
 assert x["raw_sha256"]==y["raw_sha256"]and x["actual_chain_updates"]==y["actual_chain_updates"]
 for u,v in zip(x["updates"],y["updates"]):
  assert u["weight_before"]==v["weight_before"]and u["scalar_W_sha"]==v["scalar_W_sha"]and u["alternatives"]["pareto"]==v["alternatives"]["pareto"]
  for k in ("scalar","pareto"):assert u["numeric"][k]["strict"]==v["numeric"][k]["strict"]and u["numeric"][k]["tolerant"]==v["numeric"][k]["tolerant"]
  n+=1
assert n==46
print("46 same-state scalar and Pareto clone receipts exact; all92 strict/tolerant decisions exact")
