#!/usr/bin/env python3
"""Detached actual source geometry and synthetic component protocol, no native owner."""
import argparse,json
from pathlib import Path
from ordered_transition_motor_r19 import calibrate,metrics,geometry,sha,canon
from actual_pair_evidence_r19 import extract,PIN
from synthetic_transition_motor_r19 import fixture,SEEDS
D=Path(__file__).parent

def run(pairs):
 f=tuple(x for x in pairs if x.split=='fit');c=tuple(x for x in pairs if x.split=='cal');h=tuple(x for x in pairs if x.split=='heldout');k=calibrate(f,c);k.verify();pin=k.pin
 # Held metrics after immutable FIT/CAL state; no ranking/refitting after held.
 model_rows=[]
 for m,s in k.models:
  model_rows.append(dict(rank=m.rank,adaptive_factor_bytes=dict(left=m.left.hex(),right=m.right.hex(),digest=m.digest,cap=m.cap),deranged_factor_bytes=dict(left=s.left.hex(),right=s.right.hex(),digest=s.digest,cap=s.cap),params=m.deployed_parameters,fit=[dict(adaptive=metrics(m,q),deranged=metrics(s,q),zero=metrics(None,q))for q in f],held_diagnostic=[dict(adaptive=metrics(m,q),deranged=metrics(s,q),zero=metrics(None,q))for q in h]))
 geo=[geometry(k,q)for q in f+c+h];assert k.pin==pin;k.verify();return dict(calibration=k.payload(),calibration_pin=pin,models=model_rows,geometry=geo,source_evidence=[dict(group=q.group,split=q.split,owner_sha=q.owner_sha,ledger_sha=q.ledger_sha,keys=q.keys,raw_sources=q.raw_sources,poles=[x.hex()for x in q.poles],motors=[x.hex()for x in q.motors],rows=q.rows,observation_receipts=q.observation_receipts,source_digest=q.digest)for q in f+c+h],actual_native_owner_created=False,teacher_or_response_input=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--actual',type=Path);p.add_argument('--synthetic',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert (a.actual is not None)^a.synthetic
 if a.actual is not None:
  out=dict(scope='detached actual G13h observed source-native poles, novelty groups only; no readout fit/response labels/learning claim',raw_pin=PIN,protocol_sha=sha((D/'R19_ORDERED_TRANSITION_MOTOR_PROTOCOL.md').read_bytes()),result=run(extract(a.actual)))
 else:out=dict(scope='synthetic favorable/adverse source-only transition fixtures, no native claim',protocol_sha=sha((D/'R19_ORDERED_TRANSITION_MOTOR_PROTOCOL.md').read_bytes()),worlds=[dict(seed=s,law='shared_rank1'if i<2 else'local_null',result=run(fixture(s,i<2)))for i,s in enumerate(SEEDS)])
 with a.out.open('x')as f:f.write(canon(out).decode()+'\n')
 if a.actual is not None:rs=[out['result']]
 else:rs=[w['result']for w in out['worlds']]
 for r in rs:print(dict(accepted=r['calibration']['accepted'],rank=r['calibration']['rank'],theta=r['calibration']['theta'],active=sum(x['adaptive_activated']for x in r['geometry']),cal=[(x['rank'],x.get('mean_cal_risk'),x['accepted'])for x in r['calibration']['report']]))
if __name__=='__main__':main()
