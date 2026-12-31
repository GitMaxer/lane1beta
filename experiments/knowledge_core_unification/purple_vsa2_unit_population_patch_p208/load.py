"""Independent threshold tests of actual patch arithmetic, no runtime mutation."""
import hashlib,re,types
from pathlib import Path
import torch

def patched_module():
    p=Path(__file__).parent;root=p.parents[2];src=(root/'ziwago/cognition/language/scalable_events.py').read_text();assert hashlib.sha256(src.encode()).hexdigest()==(p/'base_sha.txt').read_text().strip()
    old=src.splitlines(keepends=True);lines=(p/'scalable_events_unit_population.patch').read_text().splitlines(keepends=True);out=[];i=0;j=2
    while j<len(lines):
        match=re.match(r'@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@',lines[j]);assert match;target=int(match.group(1))-1;out.extend(old[i:target]);i=target;j+=1
        while j<len(lines) and not lines[j].startswith('@@'):
            sign,body=lines[j][0],lines[j][1:]
            if sign in ' -':assert old[i]==body;i+=1
            if sign in ' +':out.append(body)
            j+=1
    out.extend(old[i:]);m=types.ModuleType('ziwago.cognition.language._p208_test');m.__package__='ziwago.cognition.language';exec(compile(''.join(out),'<candidate-patch>','exec'),m.__dict__);return m

