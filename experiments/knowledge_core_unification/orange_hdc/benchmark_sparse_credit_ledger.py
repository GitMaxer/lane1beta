from pathlib import Path
import json,sys,time
from benchmark_native_credit_ledger import source
from native_credit_ledger import decode
from sparse_credit_ledger import recover
from transition_base_scores import compact
from native_flat_scope import require,t_sha
def run(out,archive,manifest,actual,assets,ledger_path,ledger_manifest):
 W,m=source(archive,manifest,assets);original=json.loads(ledger_manifest.read_text());require(t_sha(W)==original['initial_sha'],'exact actual initial W')
 l=decode(ledger_path.read_bytes(),original['archive_sha']);base=compact(W);del W
 t=time.perf_counter();snapshots,stats=recover(base,l);elapsed=time.perf_counter()-t
 require([r['sha']for r in stats['phases']]==[original['A_sha'],original['B1_sha'],original['B3_sha']],'all exact actual phase W digest')
 out.write_text(json.dumps(dict(status='complete',source_sha=original['source_sha'],ledger_sha=original['archive_sha'],actual_original_bytes=516*50257*4,logical_dense_three_phase_bytes=516*50257*4*3,elapsed_s=elapsed,dense_recover_s=original['recover_s'],**stats,no_native_return=True),indent=2)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
