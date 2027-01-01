import json
from pathlib import Path

def test_original_archive_best_first():
    p=Path(__file__).with_name('archive.json');d=json.loads(p.read_text());a=[r for v in d for r in v['arms'].values()]
    assert tuple(v['seed'] for v in d)==(28451,28453,28457)
    assert sum(r['selected_exact'] for r in a)==sum(r['groups'] for r in a)==118
    assert sum(r['predicted_stock_saved'] for r in a)==13 and sum(r['predicted_active_saved'] for r in a)==7
    assert sum(r['shadow']+r['stock_probes']+r['active_previews'] for r in a)==266
    assert all(v['added_native_ticks']==0 for v in d)
