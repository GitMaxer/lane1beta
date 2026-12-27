"""CPU local legacy readout receipt controls, no new learning mechanism."""
from pathlib import Path
import sys, json
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parents[2]/'tests')]
from test_nightlab_09_acl_admission import fixture,raw,teach
from ziwago.organism.trainer_handoff import data_sha256

def run():
    controls=[];invalid=[]
    for acl in [False,True]:
        for dcc in [False,True]:
            for tile in [8,16]:
                for mode in ['sequence','batch','token']:
                    ro=fixture(dcc=dcc,tile=tile);ro.acl_enabled=acl
                    for iteration in range(3):
                        result=teach(ro,mode)
                        controls.append([acl,dcc,tile,mode,iteration,raw(ro),data_sha256(ro.export_state_dict()),data_sha256(result)])
    for mode in ['sequence','batch','token']:
        for field,val in [('acl_dt',0.),('acl_tile_size',1.5),('acl_tile_size',0),('acl_tile_size',True)]:
            ro=fixture(dcc=True);ro.acl_enabled=False;setattr(ro,field,val)
            before=raw(ro);receipt={'mode':mode,'field':field,'value':str(val),'vocab_before':len(ro.col_to_tok),'poles_before':len(ro.w_ca3_attractors)}
            try:teach(ro,mode);receipt['status']='accepted'
            except ValueError as exc:receipt['status']='rejected';receipt['reason']=str(exc)
            receipt.update(unchanged=before==raw(ro),vocab_after=len(ro.col_to_tok),poles_after=len(ro.w_ca3_attractors),dcc_created=ro._dcc is not None,tiles=None if ro._dcc is None else ro._dcc.n_zones)
            invalid.append(receipt)
    return {'ordinary':controls,'invalid':invalid}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
