import json
from pathlib import Path
from dataclasses import asdict
from theta import *
if __name__=='__main__':
 train=mark_rows('train');cal=mark_rows('cal');theta=fit(train);tr=scored(theta,train);cv=scored(theta,cal);p,a,b,n=calibrate(tr,cv)
 Path('train.json').write_bytes(encode(tr));Path('cal.json').write_bytes(encode(cv));lock=dict(theta=asdict(theta),theta_sha=theta.pin,policy=asdict(p),train=a,cal=b,feasible=n,grid=GRID,splits=SPLITS,train_sha=sha(tr),cal_sha=sha(cv),code_sha=sha256(Path('CODE_SHA256').read_bytes()).hexdigest());Path('policy.json').write_bytes(encode(dict(locked=lock,sha256=sha(lock))));print(json.dumps(lock,indent=2))
