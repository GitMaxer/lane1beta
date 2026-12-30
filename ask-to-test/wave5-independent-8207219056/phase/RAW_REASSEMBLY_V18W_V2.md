# Exact raw reconstruction, V18-W v2 bounded raw tensor refusal
From runV18Wv2/raw_parts: sha256sum -c SHA256SUMS ; cat v18_within3679.jsonl.gz.part* | gzip -dc > ../v18_within3679.jsonl ; sha256sum ../v18_within3679.jsonl
Expected b8376446321b98d8bd838f5f483d73b0a50e8bfce5530d48f93f2bf5f4d88302 ; exact reconstruction verified. Frozen v1 prestart and strict historical V18 refusal are separate.
