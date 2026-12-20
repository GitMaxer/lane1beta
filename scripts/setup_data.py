"""Verify the pinned v1.0 data and Stanza assets without loading the organism."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import functools
import hashlib
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ziwago/v1_spec/assets/config_v1.0.yaml"
UD_SOURCE = "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.15/"
CONSTANTS = {
    "spec_version": "1.0", "d": 128, "d_h": 32, "d_l": 32, "R": 9,
    "M": 256, "M_a": 32, "K_mem": 32, "gamma": 10, "lambda": 0.8,
    "theta_a": 0.5, "L_max": 32, "k_roll_max": 31,
    "seeds": [42, 43, 44], "p_noise": [0.0, 0.05, 0.10, 0.20, 0.30],
    "bootstrap_n": 10000, "bootstrap_seed": 2025,
    "stanza_version": "1.8.2", "stanza_lang": "en", "ud_ewt_version": "2.15",
}
PROCESSORS = {
    "tokenize": "combined", "mwt": "combined", "pos": "combined_charlm",
    "lemma": "combined_nocharlm", "depparse": "combined_charlm",
}
UPOS = frozenset("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())


def emit(event, **fields):
    logging.getLogger("v1_setup").info(json.dumps({"event": event, **fields}, ensure_ascii=False))


def load_config(path=CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key, expected in CONSTANTS.items():
        if config.get(key) != expected:
            raise ValueError(f"v1.0 config mismatch: {key}={config.get(key)!r}, expected {expected!r}")
    if set(config["stanza_processors"].split(",")) != set(PROCESSORS):
        raise ValueError("Stanza must include tokenize,mwt,pos,lemma,depparse")
    return config


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download_ud(path, expected_sha256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    url = UD_SOURCE + path.name
    try:
        with urlopen(url, timeout=60) as response, tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".download", delete=False) as out:
            temporary = Path(out.name)
            while block := response.read(1024 * 1024):
                out.write(block)
        if digest(temporary) != expected_sha256:
            raise ValueError(f"Downloaded UD SHA256 mismatch: {url}")
        if path.exists():
            raise FileExistsError(f"Refusing to replace existing data: {path}")
        temporary.replace(path)
        emit("download", url=url, path=str(path))
    except Exception as error:
        raise RuntimeError(f"Required UD data unavailable: {path}; download {url} failed: {error}") from error
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_conllu(path):
    sentences, rows = [], []

    def finish():
        if not rows:
            return
        ids = [int(row[0]) for row in rows]
        if ids != list(range(1, len(rows) + 1)):
            raise ValueError(f"Non-contiguous token IDs in {path}: {ids}")
        if sum(row[6] == "0" for row in rows) != 1:
            raise ValueError(f"Expected one dependency root in {path}, sentence {len(sentences) + 1}")
        for row in rows:
            token_id, head = int(row[0]), int(row[6])
            if head < 0 or head > len(rows) or head == token_id:
                raise ValueError(f"Invalid dependency head in {path}: {row}")
            if (head == 0) != (row[7] == "root"):
                raise ValueError(f"Inconsistent dependency root in {path}: {row}")
        sentences.append(tuple(rows))
        rows.clear()

    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.rstrip("\r\n")
            if not line:
                finish()
                continue
            if line.startswith("#"):
                continue
            fields = tuple(line.split("\t"))
            if len(fields) != 10:
                raise ValueError(f"{path}:{line_number}: expected 10 CoNLL-U columns")
            if "-" in fields[0] or "." in fields[0]:
                continue
            if not fields[0].isdigit() or not fields[6].isdigit():
                raise ValueError(f"{path}:{line_number}: invalid token/head ID")
            if fields[3] not in UPOS or not fields[7] or fields[7] == "_":
                raise ValueError(f"{path}:{line_number}: missing UPOS/dependency label")
            if not fields[1] or not fields[2]:
                raise ValueError(f"{path}:{line_number}: empty surface/lemma")
            rows.append(fields)
    finish()
    if not sentences:
        raise ValueError(f"Empty CoNLL-U data: {path}")
    return sentences


def vocabulary_counts(sentences):
    lemmas, concepts = Counter(), Counter()
    missing = 0
    for sentence in sentences:
        for row in sentence:
            if row[3] == "PUNCT":
                continue
            if row[2] == "_" and row[1] != "_":
                missing += 1
                continue
            lemmas[row[2]] += 1
            concepts[(row[2], row[3])] += 1
    return lemmas, concepts, missing


def oov(counts, vocabulary):
    total = sum(counts.values())
    unknown = sum(count for key, count in counts.items() if key not in vocabulary)
    return {"unknown_tokens": unknown, "tokens": total, "rate": unknown / total if total else 0.0}


def verify_ud(config):
    counts = {}
    for split in ("train", "dev", "test"):
        path = Path(config[f"ud_ewt_{split}"])
        alternate = ROOT / "data/ud_ewt" / path.name
        if not path.exists() and alternate.exists():
            path = alternate
        expected = config["ud_ewt_sha256"][split]
        if not path.exists():
            download_ud(path, expected)
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"Existing UD SHA256 mismatch, not overwritten: {path}: {actual} != {expected}")
        sentences = read_conllu(path)
        counts[split] = vocabulary_counts(sentences)
        emit("ud_split", version=config["ud_ewt_version"], split=split, path=str(path),
             source=UD_SOURCE + path.name, sha256=actual, bytes=path.stat().st_size,
             sentences=len(sentences), tokens=sum(map(len, sentences)),
             missing_lemmas=counts[split][2])
    train_lemmas, train_concepts, _ = counts["train"]
    for split, (lemmas, concepts, missing) in counts.items():
        emit("oov", split=split,
             reference="full UD train vocabulary; non-PUNCT token occurrences; case-sensitive gold lemmas",
             lemma=oov(lemmas, train_lemmas), lemma_upos=oov(concepts, train_concepts),
             excluded_missing_lemmas=missing,
             v1_top255_oov="not computed: service-token definition is absent from the protocol")


def ensure_stanza():
    try:
        installed = metadata.version("stanza")
    except metadata.PackageNotFoundError:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "stanza==1.8.2"], check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError("Required Stanza 1.8.2 is absent and installation failed; no fallback") from error
        installed = metadata.version("stanza")
    if installed != "1.8.2":
        raise RuntimeError(f"Expected Stanza 1.8.2, found {installed}; existing package not replaced")
    import stanza
    emit("versions", python=sys.version, stanza=stanza.__version__,
         torch=metadata.version("torch"), numpy=metadata.version("numpy"),
         lemmatizer="Stanza 1.8.2 / en / combined_nocharlm",
         upos_tagger="Stanza 1.8.2 / en / combined_charlm")
    return stanza


def model_manifest(model_dir):
    resources = json.loads((model_dir / "resources.json").read_text(encoding="utf-8"))
    english = resources["en"]
    manifest = {}

    def add(processor, package):
        path = (model_dir / "en" / processor / (package + ".pt")).resolve()
        if path in manifest:
            return
        entry = english[processor][package]
        manifest[path] = entry["md5"]
        for dependency in entry.get("dependencies", []):
            add(dependency["model"], dependency["package"])

    for processor, package in PROCESSORS.items():
        add(processor, package)
    return manifest


def ensure_models(stanza, model_dir):
    resources = model_dir / "resources.json"
    missing = not resources.is_file()
    if not missing:
        missing = any(not path.is_file() for path in model_manifest(model_dir))
    if missing:
        try:
            stanza.download("en", model_dir=str(model_dir), processors=PROCESSORS, package=None,
                            resources_version="1.8.0", verbose=False)
        except Exception as error:
            raise RuntimeError(f"Required English Stanza assets absent; download failed: {error}") from error
    manifest = model_manifest(model_dir)
    for path, expected_md5 in manifest.items():
        if digest(path, "md5") != expected_md5:
            raise ValueError(f"Stanza model checksum mismatch, unsafe loading refused: {path}")
        emit("stanza_model", path=str(path), bytes=path.stat().st_size,
             sha256=digest(path), md5=expected_md5)
    emit("stanza_resources", path=str(resources), sha256=digest(resources), resources_version="1.8.0")
    return manifest


@contextmanager
def trusted_stanza_load(torch, manifest):
    original = torch.load

    @functools.wraps(original)
    def load(filename, *args, **kwargs):
        if not isinstance(filename, (str, os.PathLike)):
            raise ValueError("Stanza compatibility loader accepts only verified model paths")
        path = Path(filename).resolve()
        if path not in manifest or digest(path, "md5") != manifest[path]:
            raise ValueError(f"Unverified model refused: {path}")
        kwargs["weights_only"] = False
        return original(filename, *args, **kwargs)

    # This process-wide patch is confined to the single-threaded setup process.
    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def verify_pipeline(stanza, model_dir, manifest):
    import torch
    torch.set_num_threads(4)
    original = torch.load
    with trusted_stanza_load(torch, manifest):
        pipeline = stanza.Pipeline("en", model_dir=str(model_dir), processors=PROCESSORS, package=None,
                                   download_method=None, use_gpu=False, verbose=False)
        document = pipeline("The tardigrades survive extreme radiation by producing protective proteins.")
    if torch.load is not original:
        raise RuntimeError("torch.load was not restored")
    words = [word for sentence in document.sentences for word in sentence.words]
    if not words or any(not word.lemma or not word.upos or not word.deprel or word.head is None
                        for word in words):
        raise RuntimeError("Stanza verification lacks lemma/UPOS/dependency output")
    emit("stanza_probe", device="cpu", torch_load_restored=True,
         words=[{"text": w.text, "lemma": w.lemma, "upos": w.upos,
                 "head": w.head, "deprel": w.deprel} for w in words])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--log", type=Path, default=ROOT / "logs/setup.log")
    args = parser.parse_args(argv)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("v1_setup")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(args.log, encoding="utf-8"), logging.StreamHandler(sys.stdout)]
    for handler in handlers:
        logger.addHandler(handler)
    try:
        emit("setup_start", utc=datetime.now(timezone.utc).isoformat(), config=str(args.config))
        config = load_config(args.config)
        stanza = ensure_stanza()
        verify_ud(config)
        model_dir = Path(config["stanza_model_dir"])
        manifest = ensure_models(stanza, model_dir)
        verify_pipeline(stanza, model_dir, manifest)
        emit("setup_ok", ud_version=config["ud_ewt_version"], stanza_version=stanza.__version__)
        return 0
    except Exception as error:
        emit("setup_error", error_type=type(error).__name__, message=str(error))
        logger.exception("Setup failed; no silent fallback")
        return 1
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
