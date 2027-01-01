import json
from pathlib import Path
P=Path(__file__).parent
def test_actual_native():
 r=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28321,28323,28327)]
 assert all(x['status']=='complete' for x in r)
 assert sum(x['committed'] for x in r)==440 and sum(x['speculative'] for x in r)==127
 a=[s for x in r for s in x['sources']];assert len(a)==6
 assert sum(s['arms']['baseline']['speculative'] for s in a)==78 and sum(s['arms']['prior']['speculative'] for s in a)==49
 assert sum(s['paired']['same_actual'] for s in a)==40 and sum(s['paired']['same_root'] for s in a)==40
 assert sum(s['paired']['observed_refused'] for s in a)==29 and sum(s['paired']['unknown'] for s in a)==1 and sum(s['paired']['observed_qualified'] for s in a)==0
 assert all(s['arms']['baseline']['field']==s['arms']['prior']['field']=='qualified_support_assisted' and s['arms']['baseline']['error']==s['arms']['prior']['error'] and s['arms']['baseline']['spent']==s['arms']['prior']['spent'] and s['arms']['baseline']['committed']==s['arms']['prior']['committed'] for s in a)
