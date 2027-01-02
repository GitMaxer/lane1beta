import sys,runpy
from pathlib import Path
import block_margin_policy as policy
f=Path(sys.argv.pop(1)).open('x')
restore=policy.install(f)
try:
 script=sys.argv.pop(1);sys.argv=[script,*sys.argv[1:]]
 runpy.run_path(script,run_name='__main__')
finally:restore();f.close()
