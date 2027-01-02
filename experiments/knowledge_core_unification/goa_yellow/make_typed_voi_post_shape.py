"""Generate shape-granted exact post read from pinned shared reader."""
from pathlib import Path
from hashlib import sha256
import sys
src=Path(sys.argv[1]).read_bytes()
assert sha256(src).hexdigest()=='f967fb1e58c785e46a2d10782167804b3dd3455549f5e5c3e7dae86ed06a8e7e'
body='def read_typed_post_shape('+src.decode().split('def read_typed_post_shared(',1)[1]
body=body.replace("cost={k:0 for k in vars(SharedPostCost())};labels=(None,None,None,None);shape=False","cost={k:0 for k in vars(SharedPostCost())};labels=(None,None,None,None);shape=False;actual_shapes=[];required=None",1)
body=body.replace("z=SharedTypedPostRead(status,reason,*labels,results,SharedPostCost(**cost),budget,shape,bool(results))","z=ShapeTypedPostRead(status,reason,*labels,results,SharedPostCost(**cost),budget,shape,bool(results),tuple(actual_shapes) if shape else (),required if shape else None)",1)
body=body.replace("if budget<SHARED_POST_RESERVE:return finish('deferred','shared_post_reserve_unavailable')","if budget<MIN_POST_RESERVE:return finish('deferred','shape_post_reserve_unavailable')",1)
body=body.replace("if not g:expected.append(());continue","if not g:expected.append(());actual_shapes.append(0);continue",1)
body=body.replace("if not first:expected.append(());continue","if not first:expected.append(());actual_shapes.append(1);continue",1)
body=body.replace("expected.append(((second[0].obj,'conditional'),) if second else ())","expected.append(((second[0].obj,'conditional'),) if second else ());actual_shapes.append(3 if second else 2)",1)
body=body.replace("cost['shape_guard']=m.work;shape=True","""cost['shape_guard']=m.work;shape=True
        if m.work>GUARD_FIXED+sum(SHAPE_GUARD[s] for s in actual_shapes):return finish('refused','shape_guard_meter_contract_changed')
        required=m.work+ADMISSION_WORK+sum(SUBJECT_CHECK_GRANT+SHAPE_FLAT_GRANT[s]+SHAPE_MENU[s] for s in actual_shapes)+BATCH_FINAL_GRANT
        if required>budget:return finish('deferred','actual_shape_grant_unavailable')""",1)
body=body.replace("for q,truth in zip(queries,expected):","for q,truth,s in zip(queries,expected,actual_shapes):",1)
body=body.replace("selection,selected,FLAT_GRANT)","selection,selected,SHAPE_FLAT_GRANT[s])",1)
body=body.replace("cost['logical']+=FLAT_GRANT","cost['logical']+=SHAPE_FLAT_GRANT[s]")
body=body.replace("0<=work<=FLAT_GRANT","0<=work<=SHAPE_FLAT_GRANT[s]")
body=body.replace("if work>FLAT_WORK_UPPER or c.extraction.work_units>EXTRACTION_UPPER or c.verification.work_units>VERIFICATION_UPPER or c.proof.work>REASON_UPPER:","if (len(c.extraction.view.slots),len(c.extraction.view.edges))!=SHAPE_SLOT_EDGE[s] or work>SHAPE_FLAT_WORK[s] or c.extraction.work_units>SHAPE_EXTRACTION[s] or c.verification.work_units>SHAPE_VERIFY[s] or c.proof.work>SHAPE_REASON[s]:")
body=body.replace("work,0,FLAT_GRANT)","work,0,SHAPE_FLAT_GRANT[s])")
body=body.replace("qm=_Ledger(MENU_GRANT)","qm=_Ledger(SHAPE_MENU[s])")
header=Path(__file__).with_name('typed_voi_post_shape_header.txt').read_text()
Path(sys.argv[2]).write_text(header+'\n'+body)
