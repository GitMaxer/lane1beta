from pathlib import Path
import json
from dataclasses import asdict
from hashlib import sha256
from factor import *
def serial(data):
 return [dict(rows=[dict(r)|{'field':r['field'].rows} for r in rows],banks={f:{k:{'field':v[0].rows,'pins':v[1]} for k,v in bank.items()} for f,bank in banks.items()}) for rows,banks in data]
if __name__=='__main__':
 train=data('train');cal=data('cal');theta=fit(train);policies={mode:{f:fit_policy(train,cal,f,theta.weights[f] if mode=='learned' else (1/8,)*8) for f in FACTORS} for mode in ('learned','uniform')};tr=serial(train);cv=serial(cal);Path('train.json').write_bytes(encode(tr));Path('cal.json').write_bytes(encode(cv));lock=dict(theta=asdict(theta),theta_sha=theta.pin,policies=policies,grid=GRID,splits=SPLITS,train_sha=sha(tr),cal_sha=sha(cv),code_sha=sha256(Path('CODE_SHA256').read_bytes()).hexdigest());Path('policy.json').write_bytes(encode(dict(locked=lock,sha256=sha(lock))));print(json.dumps(lock,indent=2))
