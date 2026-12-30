"""Read-only verified GPT-2 BPE layout adapter for the pinned peer engine."""
from contextlib import contextmanager
from pathlib import Path
import tempfile,hashlib
# Same source pins shared by native BPE source and peer acquired_position_runner.
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def exact_bytes(root):
    data={}
    for name,pin in ASSETS.items():
        p=root/name
        if not p.is_file():raise RuntimeError('missing pinned GPT-2 BPE '+name)
        with p.open('rb') as f:raw=f.read(4*1024*1024+1)
        if len(raw)>4*1024*1024 or hashlib.sha256(raw).hexdigest()!=pin:raise RuntimeError('wrong pinned GPT-2 BPE '+name)
        data[name]=raw
    return data
@contextmanager
def peer_asset_root(root):
    root=Path(root).resolve();nested=root/'data'/'gpt2'
    if nested.exists():
        exact_bytes(nested);yield root;return
    data=exact_bytes(root)
    with tempfile.TemporaryDirectory(prefix='orange-peer-bpe-')as tmp:
        target=Path(tmp)/'data'/'gpt2';target.mkdir(parents=True)
        for name,raw in data.items():
            (target/name).write_bytes(raw)
        exact_bytes(target);yield Path(tmp)
