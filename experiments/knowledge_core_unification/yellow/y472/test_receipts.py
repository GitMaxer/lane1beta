import json,hashlib,os
from pathlib import Path
import pytest

def test_actual_recovery_receipts():
 p=Path(__file__).parent;a=[json.loads((p/f'audit_{s}.json').read_text()) for s in (27593,27683)];manifest=json.loads((p/'raw_manifest.json').read_text());assert all(r['status']=='complete' and r['archive_sha']==manifest[f"actual_{r['seed']}.json"] for r in a)
 assert all(a[0]['replay'].values())
 keys=('historical_exact_score_receipts','current_prior_exact_score_receipts','held_repair_exact_score_receipts','actual_recovered_FIT_score_receipts');assert sum(len(r[k]) for r in a for k in keys)==87
 assert all(r['represented_norm']<=r['stock_cap'] and min(r['historical_old_margin_D'])>.02 for r in a)
 for mode,n in [('prior_B',6),('stock_C',0),('margin_repair',12),('matched_sham',4)]:assert sum(v['correct'] and v['natural_eos'] and bool(v['output']) for r in a for v in r['arms'][mode])==n

def test_raw_archive_optional():
 d=os.environ.get('Y472_RAW_DIRECTORY')
 if not d:pytest.skip('full raw receipts remain in experiment workspace; exact manifest committed')
 for name,sha in json.loads(Path(__file__).with_name('raw_manifest.json').read_text()).items():assert hashlib.sha256((Path(d)/name).read_bytes()).hexdigest()==sha
