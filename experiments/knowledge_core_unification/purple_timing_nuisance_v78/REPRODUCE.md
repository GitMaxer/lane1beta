# Reproduce P78

Use NumPy in Python3. No torch, tokenizer, native training, GPU or model checkpoint is needed. Supply exact published P61 and P72 directories, which include split compressed typed native read ledgers, manifests, audited metadata and exact source/motor/owner receipts. The runner verifies both complete manifests before use. Sealed packet SHA256s are P61 1fd45e0e6d7eef5f20e68e82050bf17589500aaa3a9e6e485c19ede91ba8492e, P72 d83d6e7e65d0673e3d89efceca0d8d09cc519b5d39a8d554bf05d01df05e3d8d.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m unittest -v test_nuisance_basis
    python nuisance_basis.py "$P61" "$P72" --out replay.json
    cmp replay.json result.json
    sha256sum -c SHA256SUMS

Floating-point SVD and QR may produce tiny platform-dependent arithmetic differences. This execution replayed exactly on the same numerical platform, with the input typed native read bytes hash verified. A numerical threshold or version difference must be reported, not tuned to meet the gate. The source full-score hashes and native winner metadata are verified by the earlier P61/P72 full raw audits, not reconstructed from the compact score receipts; no projected scores, W transport, native trajectory replay, or semantic answer labels are part of P78.
