"""Existing actual source-qualified first feature and private W score shadow."""
import time,torch
from native_flat_scope import require,t_sha
from packed_bank_scores import packed_scores
from relation_acquisition import B,BH

def audit(capture,bank,key):
    bank._base();rec=bank.banks.get(key);require(rec is not None,'actual source private bank exists')
    cols,values,pins=rec
    require(t_sha(cols)==pins[0]and t_sha(values)==pins[1]and capture['pins']['old']==bank.base_sha and capture['pins']['new']==pins[2],'exact current private absolute W receipt and existing native score capture')
    rows=[]
    for sid in B+BH:
        z=capture['proof'][sid]
        if z is None or z['key']!='new':rows.append(dict(source=sid,status='source_or_event_refused'));continue
        f=z['feature'];w=capture['weights']['new']
        t=time.perf_counter();strict=f@w;strict_s=time.perf_counter()-t
        if t_sha(strict)!=z['receipt']['scores_sha']:
            rows.append(dict(source=sid,status='native_score_hash_refused'));continue
        t=time.perf_counter();packed=packed_scores(f,bank.base,cols,values,16);packed_s=time.perf_counter()-t
        rows.append(dict(source=sid,status='actual_packed_shadow',source_proof=z['source'],feature_sha=t_sha(f),
                         strict_sha=t_sha(strict),packed_sha=t_sha(packed),exact=t_sha(strict)==t_sha(packed),bit_mismatches=int((strict.view(torch.int32)!=packed.view(torch.int32)).sum()),strict_s=strict_s,packed_s=packed_s,columns=len(cols),no_execution_authority=True))
    bank._base();require(bank.banks.get(key)is rec and t_sha(cols)==pins[0]and t_sha(values)==pins[1],'actual source private bank unchanged')
    return dict(status='read_only_actual_score_shadow',rows=rows,exact=sum(z.get('exact',False)for z in rows),no_runtime_return=True)
