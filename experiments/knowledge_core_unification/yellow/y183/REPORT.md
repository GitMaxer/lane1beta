# Y183 deterministic research evidence integrity index
Git snapshot 05217ac81c2d7201cbc490b36ce6053f4ec2aa66 prior to
index publication; phases Y25..Y182 (158 tracked phase dirs).
Four focused tests PASS, known repository phase-relative
manifest path conventions normalized explicitly; reject
symlink, arbitrary parent paths and untracked entries.

- 1,664 bounded SHA256 manifest entries verified.
- 329 large entries deliberately deferred (>8 MiB each);
  their previous independent archive proof remains scoped.
- Zero bounded manifest findings after narrowly refreshing
  three outdated report hashes Y154/Y155/Y157. Verified old
  and new exact report bytes at commit44c1de7, new is an
  append of fresh actual evidence; no binary artifact hash
  changed. Preserved before-refresh index for audit.
- 59 distinct exact original raw archive receipts with
  aggregate original 19,032,213,688 B, plus earlier archive
  formats not counted here. These include preserved failures,
  not a count of successful native owners or unique tasks.
- 36 independent native W-chain PASS artifacts; not
  independent seed/owner count.

The index links phase docs by relative path, hash, byte size,
archive/chain status. Does not read external files, execute
archives, or claim unverified large files checked in this pass.
Rerun the same index at cycle cutoff with final phase range.
No main/shared/default changes.
