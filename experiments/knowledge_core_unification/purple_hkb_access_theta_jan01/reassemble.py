"""Join transparent, individually inspectable world JSON tables exactly."""
from pathlib import Path
import json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from results_compact import expand

def assemble(root=Path('.')):
    parts=json.loads((root/'held_parts.json').read_bytes());require(parts['version']=='theta.held-transparent-parts.v1' and len(parts['worlds'])==4,'manifest')
    worlds=[]
    for i,rec in enumerate(parts['worlds']):
        require(rec['file']==f'held_world_{i+1}.json','expected file');b=(root/rec['file']).read_bytes();require(len(b)==rec['bytes'] and sha256(b).hexdigest()==rec['sha256'],'world SHA');worlds.append(json.loads(b))
    raw=encode(parts['metadata']|{'worlds':worlds});require(sha256(raw).hexdigest()==parts['compact_sha256'],'compact SHA');return raw
if __name__=='__main__':
    raw=assemble();Path('held_compact.json').write_bytes(raw);Path('held.json').write_bytes(expand(raw));print('exact compact and original held SHA verified')
