import hashlib,json
from index import collect
def test_bounded_and_stale(tmp_path):
 p=tmp_path/"y25";p.mkdir();(p/"REPORT.md").write_text("actual")
 (p/"big.bin").write_bytes(b"x"*100)
 h=hashlib.sha256(b"actual").hexdigest()
 (p/"SHA256SUMS").write_text(h+"  REPORT.md\n"+h+"  big.bin\n"+h+"  ../private\n")
 t={"y25/REPORT.md","y25/big.bin","y25/SHA256SUMS"}
 # max_file also bounds manifest; use larger manifest limit, small entries.
 r=collect(tmp_path,t,25,25,max_file=512)
 assert r["phase_directories"]==1 and r["verified_bounded_manifest_entries"]==1 and len(r["manifest_findings"])==2
def test_unique_archive_and_chain(tmp_path):
 raw="1"*64
 for n in(25,26):
  p=tmp_path/f"y{n}";p.mkdir();(p/"a.archive.json").write_text(json.dumps(dict(status="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE",raw_sha256=raw,raw_bytes=100)))
  (p/"a.chain.json").write_text(json.dumps(dict(status="INDEPENDENT_TEST_PASS",raw_sha256=raw)))
 t={f"y{n}/{s}"for n in(25,26)for s in("a.archive.json","a.chain.json")}
 r=collect(tmp_path,t,25,26);assert r["exact_archive_receipts"]==2 and r["unique_exact_raw_streams"]==1 and r["unique_exact_raw_bytes"]==100 and r["independent_chain_artifacts"]==2
def test_symlink_not_read(tmp_path):
 p=tmp_path/"y25";p.mkdir();f=tmp_path/"private";f.write_text("hidden");(p/"REPORT.md").symlink_to(f)
 r=collect(tmp_path,{"y25/REPORT.md"},25,25);assert not r["phases"][0]["documents"]
def test_manifest_three_known_roots(tmp_path):
 p=tmp_path/"y25";p.mkdir();(p/"REPORT.md").write_text("actual")
 h=hashlib.sha256(b"actual").hexdigest()
 (p/"SHA256SUMS").write_text(h+"  ./REPORT.md\n"+h+"  yellow/y25/REPORT.md\n"+h+"  experiments/knowledge_core_unification/yellow/y25/REPORT.md\n")
 t={"y25/REPORT.md","y25/SHA256SUMS"}
 r=collect(tmp_path,t,25,25);assert r["verified_bounded_manifest_entries"]==3 and not r["manifest_findings"]
