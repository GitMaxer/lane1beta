from .study import CHECKPOINTS,CAPS,MODES,SEEDS,MAX_TOKENS,results_gate


def test_frozen_protocol_checkpoints_and_caps():
    assert CHECKPOINTS==(0,5,6,7,10)and CAPS==(0,2)and MODES==('native','consistent')and len(SEEDS)==3 and MAX_TOKENS==3


def test_stage5_transient_does_not_replace_fixed_retention_gate():
    def row(prompt,target,positive,held=False):
        return dict(prompt=prompt,qualification=dict(qualified=positive,expected=target),cap=2,tokens=[target]if positive else [],finish='learned_eos'if positive else 'no_mesh_event',held=held)
    p=[row('ace',6,True),row('bde',7,True)];bad=[row('ace',6,False),row('bde',7,False)];b=[*p,row('ade',6,True,True),row('bce',7,True,True)]
    stages={'5':dict(rows=p),'6':dict(rows=bad),'7':dict(rows=p),'10':dict(rows=b)}
    g=results_gate(stages,2);assert not g['qualified']and g['fixed_checkpoint_retention']['5']['distinct_targets']==[6,7]
    stages['6']={'rows':p};assert results_gate(stages,2)['qualified']
    stages['10']={'rows':bad};assert not results_gate(stages,2)['qualified']
