import gzip,json,glob,hashlib
from collections import Counter
T=Counter()
for f in sorted(glob.glob("*seed*.jsonl.gz"))+["stock_fixed_cpu.jsonl.gz"]:
 rows=[json.loads(l)for l in gzip.decompress(open(f,"rb").read()).splitlines()]
 for seed in sorted({r["seed"]for r in rows}):
  rr=[r for r in rows if r["seed"]==seed];start=rr[0];assert rr[-1]["stage"]=="complete"
  cases={x["id"]:x for x in start["cases"]};modes={r["mode"]for r in rr if r["stage"]=="arm_restored"};assert len(rr)==2+8*len(modes)
  initial_W=set()
  for off in range(1,len(rr)-1,8):
   by={x["stage"]:x for x in rr[off:off+8]};mode=by["arm_restored"]["mode"];a,b=by["train_A"],by["train_B"]
   assert by["arm_restored"]["owner"]==start["owner_sha"] and a["final_W"]==b["initial_W"]
   initial_W.add(a["initial_W"])
   for st in ("train_A","train_B"):
    t=by[st];T["train_ticks"]+=t["ticks"];T["updates"]+=sum(x["spiking_token_updates"]for x in t["training"]);T["eventless_train"]+=sum(x["spiking_eventless_tokens"]for x in t["training"])
   for st in ("before_A","after_A","after_B","fallback_stock","fallback_no_grant"):
    p=by[st]["report"];assert p["registered_vocab_count"]==50257 and p["observed_rollout_receipts_verified"]
    for row in p["rows"]:
     target=cases[row["case_id"]].get("targets");ids=row["decision_ids"]
     decisions=row["raw_decisions"]; assert [x["selected"]for x in decisions if x["selected"] is not None]==ids
     for d in decisions:
      assert d["vocabulary"]==50257
      if d["eventful"]: assert d["argmax"]==d["selected"]
     if st=="after_B":
      T["postB"]+=1;assert not row["completed_correct"]
      if "balanced" in f:T[(mode,"first")]+=int(ids[:1]==target[:1]);T[(mode,"prefix2")]+=int(ids[:2]==target[:2]);T[(mode,"held_first")]+=int(cases[row["case_id"]]["split"]=="held" and ids[:1]==target[:1])
   assert by["fallback_stock"]["owner_sha"]==by["fallback_no_grant"]["owner_sha"]
   assert by["fallback_stock"]["report"]["rows"]==by["fallback_no_grant"]["report"]["rows"]
  assert len(initial_W)==1
print(T)
