import json
from pathlib import Path
def test_actual_archive_exact_selection():
 a=json.loads(Path(__file__).with_name('archive.json').read_text());assert [r['seed'] for r in a]==[28451,28453,28457]
 q=[v for r in a for v in r['arms'].values()]
 assert sum(v['groups'] for v in q)==sum(v['selected_exact'] for v in q)==118
 assert sum(v['shadow']+v['stock_probes']+v['active_previews'] for v in q)==266
 assert sum(v['predicted_stock_saved'] for v in q)==13 and sum(v['predicted_active_saved'] for v in q)==5
 assert sum(v['skip_active_after_stock'] for v in q)==2
