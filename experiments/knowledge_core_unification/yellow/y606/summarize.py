"""Aggregate independent actual Y606 audits; compact physical metrics and hashes only."""
import json,sys
from pathlib import Path
SEEDS=(28621,28623,28627)
def summarize(path):
    owners=[json.loads((path/f'{s}.audit.json').read_text()) for s in SEEDS]
    assert [r['seed'] for r in owners]==list(SEEDS)
    assert all(r['status']=='complete' and r['admission']=='current_panel' and r['history_ticks']==128 for r in owners)
    policies={}
    for k in ('event','gibbs','markov','original','minimum_mass'):
        pick=[r['policies'][k] for r in owners]
        passed=[r['arms'][str(p['zone'])] for r,p in zip(owners,pick) if p['qualified_actual']]
        policies[k]=dict(attempted=len(pick),route_covered=sum(p['route_covered'] for p in pick),qualified_actual=len(passed),observed=sum(a['observed'] for a in passed),actual_success_tonic_units=sum(a['tonic_units'] for a in passed),actual_success_nominal_mass_units=sum(a['nominal_mass_units'] for a in passed))
    return dict(owners=owners,policies=policies,attempted_current_nominal_candidates=sum(len(r['arms']) for r in owners),actual_candidate_qualifications=sum(a['status']=='qualified_actual' for r in owners for a in r['arms'].values()),committed=sum(r['committed'] for r in owners),speculative=sum(r['speculative'] for r in owners),branch_inverse_checks=sum(r['branch_inverse_checks'] for r in owners),actual_local_checks=sum(r['actual_local_checks'] for r in owners),physical_authority=False,production_activation=False)
if __name__=='__main__':
    data=summarize(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(data,indent=2)+'\n')
