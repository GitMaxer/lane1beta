"""M461: actual live source-qualified novel joint readback on frozen fresh owner."""
import json,lzma,hashlib,random
from .source_role_readback_bank import SourceExample,AcquiredRole,SourceRoleReadbackBank
from .benchmark_factor_episode_composition import ARCHIVES
from .ordered_native_role_readback import readback
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

def novel_source_probe(core,source,train,singles,frozen,*,seed):
    raw=source.read_bytes();sha=hashlib.sha256(raw).hexdigest();j=json.loads(lzma.decompress(raw))
    assert ARCHIVES[j['seed']]==sha
    source_train={r['key']:r for r in j['cases'] if r['split']=='train'}
    rows=[SourceExample(tuple(r['visible']),tuple(r['expected_factors'][0]),r['key'])for r in source_train.values()]
    lookup={r['key']:r for r in train};acquired=[]
    for n in singles['rows']:
        if not (n['completed_correct'] and n['native_surface_verified'] and n['learned_eos'] and n['eventless_decisions']==0 and len(n['surface_ids'])==1):continue
        r=lookup[n['case_id']];src=source_train[r['source_case']]
        d=n['raw_decisions'][0]
        if d['vocabulary']!=50257 or d['argmax']!=n['surface_ids'][0] or not d['eventful']:continue
        acquired.append(AcquiredRole(r['role'],r['code'],r['key'],r['source_case'],tuple(src['visible']),n['observed_receipt_sha256']))
    owner=frozen.state['runtime_sha256'];bank=SourceRoleReadbackBank(rows,acquired,owner=owner,source_sha=sha)
    held=[r for r in j['cases'] if r['split']=='newjoint']
    # Freeze all route choices before accessing held labels or any joint output.
    plans={r['key']:bank.plan(tuple(r['visible']),owner=owner,generation=bank.generation)for r in held}
    # Repeated new formulations of the same visible facts do not represent
    # independent underlying source pairs; denominators preserve this.
    unique=len({tuple(r['visible']) for r in held})
    cases=[GenerationCase(r['key'],'novel_stock',r['prompt'],(r['expected'][0],))for r in held]
    stock=run_native_generation_probe(core,cases,max_tokens=4,max_seconds=420.,max_physical_ticks=5000,release_adaptation=False)
    assert capture_native_checkpoint(core)==frozen
    evals=[]
    for r in held:
        p=plans[r['key']]
        if p is None:continue
        assert bank.verify(p) and p.execution_permitted is False
        pair=[lookup[k]for k in p.roles]
        target=r['expected'][0]
        # Active wrong control is an actually expressed other category, not
        # corrupted authority. It is not a two-witness qualified plan.
        wrong=next((v for v in acquired if v.role==1 and v.code!=pair[1]['code']),None)
        arms={'continuous':(pair,True),'reset':(pair,False)}
        if wrong is not None:arms['wrong']=( [pair[0],lookup[wrong.prompt_id]],True)
        order=list(arms);random.Random(seed+int(hashlib.sha256(r['key'].encode()).hexdigest()[:8],16)).shuffle(order)
        responses={}
        for name in order:
            chosen,continuous=arms[name]
            assert capture_native_checkpoint(core)==frozen
            evidence=readback(core,tuple(v['prompt']for v in chosen),max_decisions=4,continuous=continuous)
            assert capture_native_checkpoint(core)==frozen
            response=' '.join(s['observed_output']for s in evidence['rows'])
            responses[name]=dict(correct=evidence['all_parts_completed'] and response==target,evidence=evidence)
        evals.append(dict(key=r['key'],source_visible=r['visible'],plan=list(p.roles),supports=[list(x)for x in p.supports],target_scored_after_routing=True,responses=responses))
    return dict(source_sha=sha,source_model=bank.model,source_context_checks=bank.checks,acquired=len(acquired),owner=owner,generation=bank.generation,held_surfaces=len(held),unique_visible_pairs=unique,qualified_plans=sum(p is not None for p in plans.values()),stock=stock,evals=evals,execution_permitted=False)
