# A15 actual Reuters multi-axis context transfer
Official Reuters-21578 corpus (research-only distribution terms, see
University of California Irvine dataset and original README). Exact downloaded
archive SHA256 3bae43c9b14e387f76a61b6d82bf98a4fb5d3ef99ef7e7075ff2ccbcf59f9d30.
No corpus, raw article content or named labels included in this repository.
Official ModApte 9603/3299, deduplicated and sanitized retained 12581,
observed label counts across five nonempty axes 117/136/91/27/22;
companies axis empty, explicit unsupported.

Fresh cohorts reserve all train docs with 3 high-exclusive unknown validation
classes; 12/15 axis×cohort cells qualified >=20 unknown-only and >=2 class n>=5,
all three EXCHANGES cells unsupported. Unknown-only heldout panel 156 pooled
axis/document observations (not necessarily independent). Independent labels
are never fed to the test query. Source and raw aggregate SHA256 pinned.

Known-only micro F1: flat SVM .8767, base OOF calibrator .7836, learned
cross-axis .7666, matched random .7636. Learned improves >=2 correct axes
compared with base (.6845/.6256) but extras .4753/.3032; SVM .8578/.1900.
Supported-unknown panel: SVM .5544 micro/.0059 >=2 axes/.0385 unknown FA;
base .4902/.1157/.0577; cross .4692/.0972/.0577; random .4071/.0790/.0769.
Cross-axis correct old knowledge 4873→4502 and rare F1 .3998→.3739 versus base.
Flat SVM is strongest overall; learned cross-axis method not promoted.
All payloads ~1.86–1.88 MB. Runtime 55.32s, RSS265576 KiB;
3/3 focused tests passed. Raw aggregate SHA256
46107a0e629d95c9019e07a664ec54f1ad84086686b4610c150b46340aeffb72.
No native claim or training/inference integration.
