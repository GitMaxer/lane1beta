import json
from pathlib import Path
def test_actual_native_reproduction_scope():
 d=json.loads(Path(__file__).with_name('summary.json').read_text());m=d['modes']
 assert d['total']==dict(old_committed=609,new_committed=361,old_preview=89,new_preview=73)
 assert m['always_stock']['old_committed']==256 and m['always_stock']['new_committed']==8
 assert m['preview_stock']['old_committed']==m['preview_stock']['new_committed']==23 and m['preview_stock']['old_preview']==55 and m['preview_stock']['new_preview']==53
 assert m['preview_active']['new_committed']==7 and m['preview_active']['new_preview']==10 and m['preview_reverse']['new_preview']==10
