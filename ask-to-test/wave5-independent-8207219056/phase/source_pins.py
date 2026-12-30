"""Wave5 native/runtime and frozen donor helper pin verification."""
import hashlib,json,sys
from pathlib import Path
SHARED='222ecf8da2bfefef2aa0f13bc231c1d1cec9347c'
ZIWAGO_TREE='ce85da1d6e40ccfb031fd356759c4c2862b54cc0'
TRAIN_TREE='7ae0bdab2877bd1266a15aef10f58aeb85085e34'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_pins(shared):
 manifest=json.loads(Path(__file__).with_name('source_pins.json').read_text())
 blue=Path(__file__).resolve().parents[2]/'lane1-multidimensional-blue'
 assert all(sha(blue/p)==v for p,v in manifest['blue_helpers'].items()),'donor source changed'
 assert all(sha(shared/p)==v for p,v in manifest['shared_native'].items()),'shared native source changed'
 # Confirm that actual imported helper modules resolve to the pinned files.
 for mod,path in manifest['modules'].items():
  assert Path(sys.modules[mod].__file__).resolve()==(blue/path).resolve(),f'helper origin mismatch {mod}'
 return manifest
