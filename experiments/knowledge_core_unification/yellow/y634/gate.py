"""Independent prerequisite: actual prior Y629 retry scope-only failure."""
from pathlib import Path
from hashlib import sha256
import json
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y620.audit_carrier import audit_four
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y634.bridge_scope import scope_rows,provenance

def gate(prior_path,retry_path):
 pd=prior_path.read_bytes();rd=retry_path.read_bytes();prior=json.loads(pd);retry=json.loads(rd);need(prior['seed']==retry['seed']==28693 and prior['status']=='robust_or_physical_refused' and retry['status']=='failed' and retry['error']=='ValueError: same actual typed source/chart bridge' and 'diag' not in retry and not retry.get('held') and not retry['cases'],'only fixed actual Y629 B-bridge provenance preflight refusal, no current source/held candidate');ar,br=scope_rows(retry,prior);need(prior['B_bridge_sha']!=retry['B_bridge_sha'] and ar['native_sha']!=br['native_sha'],'distinct archived/new owner-bound historical typed receipts and bridge identity');b,m,st,src,fits,held=fixture(28693);q=QualifiedPacket.issue(m,key(src[0]['id']));a=audit_four(prior['historical_A']['carrier'][0]['physical'],q,m);r=audit_four(retry['historical_A']['carrier'][0]['physical'],q,m);need(a['physical_digest']==r['physical_digest'] and a['field'] and r['field'],'independently actual identical historical measured physical field');reads=[retry['A_original_baseline']]+list(retry['fit'].values());
 for x in reads:_rows(x);need(x['fit'] and x['rollback_exact'],'actual earlier FIT only')
 return dict(prior_raw_sha=sha256(pd).hexdigest(),retry_raw_sha=sha256(rd).hexdigest(),prior_bridge_sha=prior['B_bridge_sha'],retry_bridge_sha=retry['B_bridge_sha'],historic_physical_digest=r['physical_digest'],historical_actual_field=True,old_provenance=provenance(ar,prior['initial_chart_sha']),retry_provenance=provenance(br,retry['initial_chart_sha']),current_source_attempts=0,held_attempts=0,physical_authority=False,scope='separate fresh within-run repeated owner, previous actual preflight mismatch only')
