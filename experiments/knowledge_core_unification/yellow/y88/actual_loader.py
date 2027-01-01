import importlib.util
from pathlib import Path
P=Path(__file__).resolve().parents[1]/"y85"/"actual.py"
s=importlib.util.spec_from_file_location("y85_source_actual",P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
load=m.load;dec=m.dec;score=m.score
