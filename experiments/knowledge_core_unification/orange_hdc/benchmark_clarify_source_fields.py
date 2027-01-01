import json,sys,random,statistics
from pathlib import Path
import panel as rp
from benchmark_prepared_fact_view import actual
from clarify_source_fields import planner,explicit_context_alternatives
def real():
    qreg,facts,queries=actual();known_context=sorted({o.context.identity for o in facts._obs.values()});rows=[]
    for q,(cue,ctx,operation) in zip(rp.source_panel(),queries):
        assert q.source_id==cue.source_id==ctx.source_id
        status,slot,digest=facts._qualify(qreg,cue,ctx,operation)
        if q.source_status=='unknown_identity':plan=dict(status='ask_identity_evidence',field='identity',choices=[])
        elif q.source_status=='unknown_context':plan=dict(status='ask_context_evidence',field='context',choices=[])
        elif q.source_status=='ambiguous_context':
            values=explicit_context_alternatives(q.context.literal,known_context)
            plan=planner([(q.cue.role,q.cue.literal,c,q.operation)for c in values]);plan['field_name']='context'if plan.get('field')==2 else None
        elif q.operation!='partner':plan=dict(status='unsupported_or_unclear_operation',field='operation',choices=[])
        elif status=='CONFLICT':plan=dict(status='ask_independent_relation_evidence',field='evidence',choices=[])
        elif status in ('UNKNOWN','INSUFFICIENT','NO_SOURCE'):plan=dict(status='ask_missing_relation_evidence',field='evidence',choices=[])
        else:
            assert status=='QUALIFIED';plan=dict(status='source_resolved_native_support_separate',field=None,choices=[])
        plan['execution_authority']=False
        rows.append(dict(source=q.source_id,observed_source_status=q.source_status,original_fact_status=status,plan=plan))
    return rows
def synthetic(seed):
    r=random.Random(seed);rows=[]
    for i in range(64):
        n=(8,16,24,32)[i%4];slots=tuple(sorted(set(tuple(f'{j}-{r.randrange(k)}'for j,k in enumerate((2,4,8,6)))for _ in range(n))))
        out={m:planner(slots,m)for m in ('expected','minimax','entropy','fixed')}
        assert out['expected']['expected_questions']<=min(out[m]['expected_questions']for m in ('minimax','entropy','fixed'))+1e-10
        assert out['minimax']['worst_questions']<=min(out[m]['worst_questions']for m in ('expected','entropy','fixed'))
        rows.append(dict(candidates=len(slots),plans=out))
    return dict(seed=seed,rows=rows)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',actual=real(),synthetic=[synthetic(17701),synthetic(17703)],no_answer_or_authority=True),indent=2)+'\n')
