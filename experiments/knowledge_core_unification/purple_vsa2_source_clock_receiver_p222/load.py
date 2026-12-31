import json,hashlib,types,subprocess,tempfile
from pathlib import Path

def patched_module():
    p=Path(__file__).parent;root=p.parents[2];bases=json.loads((p/'base_sha.json').read_text())
    with tempfile.TemporaryDirectory() as d:
        t=Path(d)
        for path,h in bases.items():
            raw=(root/path).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;x=t/path;x.parent.mkdir(parents=True,exist_ok=True);x.write_bytes(raw)
        subprocess.run(['patch','-p1','-i',str(p/'source_clock_receiver.patch')],cwd=t,check=True,stdout=subprocess.DEVNULL)
        path='ziwago/cognition/language/scalable_events.py';m=types.ModuleType('ziwago.cognition.language._p222_test');m.__package__='ziwago.cognition.language';exec(compile((t/path).read_text(),'<candidate-patch>','exec'),m.__dict__)
        parent=(t/'ziwago/cortex/spiking_language.py').read_text();compile(parent,'<candidate-parent>','exec');assert 'encoder_update.add_(temporal_extra.to(encoder_update))' in parent
        return m
