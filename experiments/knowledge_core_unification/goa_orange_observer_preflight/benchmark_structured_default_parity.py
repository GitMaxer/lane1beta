"""Run from the historical and new exact worktrees; compare canonical SHA rows."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
from experiments.knowledge_core_unification.goa_orange_integration.test_multi_calibrated_progressive_context import setup
from experiments.knowledge_core_unification.goa_orange_integration.test_multi_orientation_progressive_context import setup as family_setup
from experiments.knowledge_core_unification.goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from experiments.knowledge_core_unification.goa_orange_integration.compact_contextual_progressive_advisory import issue_compact_contextual_progressive_advisory
from experiments.knowledge_core_unification.goa_orange_integration.calibrated_interval_advisory import issue_calibrated_interval_advisory,issue_calibrated_progressive_advisory
from experiments.knowledge_core_unification.hkb.contract import encode,decode

def run():
    # Confirm the target source is the process working directory, not an
    # accidental package pulled from the fallback namespace.
    import experiments.knowledge_core_unification.goa_orange_integration.contextual_progressive_advisory as mod
    assert Path(mod.__file__).resolve().is_relative_to(Path.cwd().resolve())
    rows=[]
    def record(label,wire):rows.append((label,len(wire),sha256(wire).hexdigest()))
    for split in (False,True):
        b,c=setup(split=split)
        for engine,ctx in (('single',c[:1]),('multi',c),('multi',tuple(reversed(c)))):
            label=f'{split}:{engine}:{ctx[0].key}'
            for low in (4096,1):
                args=dict(contexts=ctx,engine=engine,max_reads=low)
                record(label+f':full:{low}',issue_contextual_progressive_advisory(b,**args).wire)
                record(label+f':compact:{low}',issue_compact_contextual_progressive_advisory(b,**args).wire)
        q=c[0].requests[0];args=dict(proof=c[0].proof,query=q.query,candidates=q.candidates,query_group=q.query_group)
        record(f'{split}:fixed',issue_calibrated_interval_advisory(b,**args,depths=((3,3),)*4).wire)
        record(f'{split}:progressive',issue_calibrated_progressive_advisory(b,**args,budget_bits=q.budget_bits).wire)
        if split:
            raw=b.dumps();obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            record('stale_multi:full',issue_contextual_progressive_advisory(b,contexts=c).wire)
            record('stale_multi:compact',issue_compact_contextual_progressive_advisory(b,contexts=c).wire)
    b,c=family_setup()
    for name,ctx in (('family',c),('local_stale_family',(replace(c[0],proof=replace(c[0].proof,orientation=replace(c[0].proof.orientation,selection_mrr=.123))),*c[1:]))):
        for low in (4096,1):
            args=dict(contexts=ctx,engine='multi_orientation',max_reads=low)
            record(name+f':full:{low}',issue_contextual_progressive_advisory(b,**args).wire)
            record(name+f':compact:{low}',issue_compact_contextual_progressive_advisory(b,**args).wire)
    return rows

if __name__=='__main__':print(json.dumps(run(),separators=(',',':'),ensure_ascii=False))
