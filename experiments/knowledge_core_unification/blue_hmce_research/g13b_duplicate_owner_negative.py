"""Controlled tiny actual CA3 component negative, never whole native owner.
Historical G13b fixture-synthetic source receipt API; not a natural event admission.
"""
import json
import torch
from test_event_only_admission import Tests,ROWS,fixture
from event_only_admission import qualify_event,admit_actual,EventLedger

def run():
    ro=Tests().make()
    q=torch.eye(64)[0]
    s=ROWS[0]
    obs=qualify_event(s,s['standalone_bpe']['ids'],s['raw'],fixture(s,q,ro),0,2,
                      'caller-owner','caller-owner','caller-W','caller-W')
    assert obs is not None
    ledger=EventLedger()
    out=[]
    u0=ro.sdr_column_usage.clone()
    row1=admit_actual(ro,obs,ledger,out.append,1)
    u1=ro.sdr_column_usage.clone()
    row2=admit_actual(ro,obs,ledger,out.append,2)
    u2=ro.sdr_column_usage.clone()
    ro2=Tests().make()
    cross=admit_actual(ro2,obs,EventLedger(),lambda z:None,1)
    result=dict(scope='actual tiny CA3 writer on explicitly synthetic fixture receipts; no full native owner or real source admission authority',
                first_row=row1,duplicate_same_observation_row=row2,duplicate_exposures=len(ledger.exposures),
                first_usage_delta=float((u1-u0).sum()),duplicate_usage_delta=float((u2-u1).sum()),
                distinct_readout_same_observation_row=cross,
                distinct_readout_identity=ro2 is not ro,
                false_native_authority_claim=False,
                recommendation='diagnostic only; require owner/epoch/lease one-shot receipt and transactional restore before active admission')
    assert (row1,row2,len(ledger.exposures),cross)==(0,0,2,0)
    assert result['first_usage_delta']==result['duplicate_usage_delta']==16.5
    return result

if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
