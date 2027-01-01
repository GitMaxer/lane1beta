import base64,json
from pathlib import Path
import pytest
import cohort_publish as p
from archive_run import restore

def fixture(tmp_path):
 raw=tmp_path/"raw";raw.mkdir();dest=tmp_path/"evidence";dest.mkdir()
 paths=[]
 for mode in ("A","B"):
  x=raw/f"{mode}.jsonl"
  x.write_bytes(p.c.canon(dict(stage="start",b64=base64.b64encode(b"shared"*1024).decode()))+p.c.canon(dict(stage="terminal",arm=mode)))
  for suffix,status in p.PROTOCOLS["y117"]:
   (dest/f"{mode}.{suffix}.json").write_text(json.dumps(dict(status=status,raw_sha256=p.sha_file(x),execution_permitted=False)))
  paths.append(x)
 return paths,dest

def test_direct_verified_cohort_and_y91_restore(tmp_path):
 paths,dest=fixture(tmp_path)
 r=p.publish("y117",paths,dest,"group")
 assert r["status"]=="EXACT_AUDITED_MATCHED_COHORT_ARCHIVE" and not r["joined_zip_materialized"]
 assert r["cohort_manifest"]["catalog_rows"]==3 and r["cohort_manifest"]["unique_blobs"]==1
 for x in paths:
  out=tmp_path/(x.stem+".out.jsonl")
  restore(dest/r["manifest"],dest/(x.stem+".archive.json"),out)
  assert out.read_bytes()==x.read_bytes()
 with pytest.raises(ValueError):p.publish("y117",paths,dest,"group")

def test_bad_audit_fails_without_archive(tmp_path):
 paths,dest=fixture(tmp_path)
 (dest/"A.chain.json").write_text(json.dumps(dict(status="INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS",raw_sha256="bad",execution_permitted=False)))
 with pytest.raises(ValueError):p.publish("y117",paths,dest,"group")
 assert not list(dest.glob("*.native.*")) and not list(dest.glob("*.archive.json"))

def test_same_name_rejected(tmp_path):
 paths,dest=fixture(tmp_path)
 with pytest.raises(ValueError):p.publish("y117",[paths[0],paths[0]],dest,"group")
 assert not list(dest.glob("*.native.*"))
