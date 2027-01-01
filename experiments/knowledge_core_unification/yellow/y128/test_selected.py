import base64,json,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y91"))
from archive_run import archive
from selected_archive import selected
from cohort_archive import canon

def fixture(tmp_path):
 raw=tmp_path/"test.jsonl";out=tmp_path/"archive";out.mkdir()
 a=dict(stage="panel",tag="A",b64=base64.b64encode(b"data"*100).decode());b=dict(stage="skip",b64=base64.b64encode(b"skip"*100).decode());t=dict(stage="terminal",status="COMPLETE")
 rows=[a,b,a,t];raw.write_bytes(b"".join(canon(x)for x in rows))
 r=archive(raw,out);return out/r["archive_manifest"],out/"test.archive.json",rows
def test_selected_order_and_duplicate(tmp_path):
 m,r,rows=fixture(tmp_path)
 assert list(selected(m,r,lambda x:x["stage"]!="skip"))==[rows[0],rows[2],rows[3]]
def test_bad_receipt_refused(tmp_path):
 m,r,rows=fixture(tmp_path);d=json.loads(r.read_text());d["cohort_manifest"]["catalog_rows"]+=1;r.write_text(json.dumps(d))
 with pytest.raises(ValueError):list(selected(m,r,lambda x:True))
def test_corrupt_part_refused(tmp_path):
 m,r,rows=fixture(tmp_path);p=m.parent/json.loads(m.read_text())["parts"][0]["file"];b=bytearray(p.read_bytes());b[0]^=1;p.write_bytes(b)
 with pytest.raises(ValueError):list(selected(m,r,lambda x:True))
