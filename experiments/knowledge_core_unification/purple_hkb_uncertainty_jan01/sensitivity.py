"""Lock secondary risk-coverage points before held evaluation."""
import json,hashlib
from pathlib import Path
import calibrate
from experiments.knowledge_core_unification.hkb.contract import encode
train=json.load(open("train.json"))["rows"];cal=json.load(open("cal.json"))["rows"]
assert all(x["split"]=="train" for x in train) and all(x["split"]=="cal" for x in cal)
p=json.load(open("policy.json"));assert hashlib.sha256(encode(p["locked"])).hexdigest()==p["sha256"]
curves={}
for risk in (0.,.05,.10):
 calibrate.TARGET_RISK=risk
 curves[str(risk)]={label:calibrate.fit(train,cal,method,residual) for label,method,residual in (
     ("scalar_calibrated","scalar",False),("scalar_residual","scalar",True),("robust","robust",True),("recurrent","recurrent",True))}
locked={"base_policy_sha":p["sha256"],"data_sha":{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ("train.json","cal.json")},"curves":curves}
print("LOCK CURVE",hashlib.sha256(encode(locked)).hexdigest(),flush=True)
open("sensitivity_policy.json","w").write(json.dumps({"sha256":hashlib.sha256(encode(locked)).hexdigest(),"locked":locked},indent=2,sort_keys=True))
