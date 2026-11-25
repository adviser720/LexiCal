"""Pinned SAILER_zh files and strict, local-only encoder loading."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


MODEL_ID = "CSHaitao/SAILER_zh"
REVISION = "7b6bd0c2f3eca94c7bf89c79469ec523080dc040"
AUTHOR_CODE_REVISION = "f5bfb4263b3f227fd800c3555debb6186f89fd75"
OFFICIAL_FILES = {
    "config.json": (842, "git_sha1", "2268322ced642a3d58eafc3791691b3c3c50bc38"),
    "pytorch_model.bin": (
        494302987, "sha256", "61c14dcaf1aec091870441cd4c77f05726cec3ad0f79bee317f72ddf240a9471"),
    "special_tokens_map.json": (125, "git_sha1", "a8b3208c2884c4efb86e49300fdd3dc877220cdf"),
    "tokenizer_config.json": (398, "git_sha1", "5f895eefac273ba819882e8598042b138a89aeed"),
    "vocab.txt": (109540, "git_sha1", "ca4f9781030019ab9b253c6dcb8c7878b6dc87a5"),
}
ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_identity(path, specification):
    size, kind, expected = specification
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing or linked model file: {path}")
    require(path.stat().st_size == size, f"Official file size mismatch: {path.name}")
    sha256, git = hashlib.sha256(), hashlib.sha1()
    git.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
            git.update(block)
    actual = git.hexdigest() if kind == "git_sha1" else sha256.hexdigest()
    require(actual == expected, f"Official file hash mismatch: {path.name}")
    return {"size": size, "sha256": sha256.hexdigest(),
            "verified_digest_type": kind, "verified_digest": actual}


def reject_overrides(directory, specifications):
    harmless = {"README.md", ".gitattributes", "optimizer.pt"}
    for path in directory.iterdir():
        if path.is_file() or path.is_symlink():
            require(path.name in set(specifications) | harmless,
                    f"Unexpected model file can override loading: {path.name}")


def verify_official_files(directory, specifications=None):
    specs = OFFICIAL_FILES if specifications is None else specifications
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(),
            f"Model directory missing or linked: {directory}")
    reject_overrides(directory, specs)
    return {name: file_identity(directory / name, spec) for name, spec in specs.items()}


def download_official_files(directory, endpoint, specifications=None):
    specs = OFFICIAL_FILES if specifications is None else specifications
    require(endpoint in ENDPOINTS, "Unapproved download endpoint")
    directory = Path(directory)
    require(not directory.is_symlink(), "Model directory cannot be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    reject_overrides(directory, specs)
    for name, specification in specs.items():
        target = directory / name
        if target.exists() or target.is_symlink():
            file_identity(target, specification)
            continue
        url = f"{endpoint}/{MODEL_ID}/resolve/{REVISION}/{name}"
        print(f"Downloading pinned {name} ({specification[0]} bytes)", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "LexiCal-SAILER-audit"})
        temporary = None
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                require(response.geturl().startswith("https://"), "Download redirected to HTTP")
                with tempfile.NamedTemporaryFile(
                        mode="wb", prefix=".download-", dir=directory, delete=False) as stream:
                    temporary = Path(stream.name)
                    count, notified = 0, 0
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        count += len(block)
                        require(count <= specification[0], "Download exceeds expected size")
                        stream.write(block)
                        if count - notified >= 50 * 1024 * 1024:
                            print(f"  {name}: {count / specification[0]:.0%}", flush=True)
                            notified = count
            file_identity(temporary, specification)
            require(not target.exists() and not target.is_symlink(),
                    f"Refusing to overwrite model file: {target}")
            os.replace(temporary, target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return verify_official_files(directory, specs)


def audit_loading_info(info):
    # Pooler and pretraining heads never contribute to last_hidden_state[:, 0].
    allowed_missing = {"pooler.dense.weight", "pooler.dense.bias"}
    missing = [key for key in info.get("missing_keys", [])
               if key.removeprefix("bert.") not in allowed_missing]
    unexpected = [key for key in info.get("unexpected_keys", [])
                  if not key.startswith(("cls.", "c_head.", "cause_head."))]
    require(not missing, f"Encoder weights were not loaded: {missing[:8]}")
    require(not unexpected, f"Unrecognized unused weights: {unexpected[:8]}")
    require(not info.get("mismatched_keys") and not info.get("error_msgs"),
            "Model loading reported shape mismatches or errors")
    return {"missing_keys": list(info.get("missing_keys", [])),
            "unused_pretraining_keys": list(info.get("unexpected_keys", [])),
            "encoder_weights_complete": True}


def load_encoder(directory, device_name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    require(device_name in ("cpu", "cuda"), "Use an explicit cpu or cuda device")
    require(device_name != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    device = torch.device(device_name)
    model, info = AutoModel.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False,
        use_safetensors=False, weights_only=True, output_loading_info=True,
        add_pooling_layer=False, attn_implementation="eager",
    )
    audit = audit_loading_info(info)
    tokenizer = AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, use_fast=True)
    require(model.config.model_type == "bert", "Expected the pinned BERT encoder")
    require(tokenizer.truncation_side == "right", "Expected right-side token truncation")
    model.eval().requires_grad_(False)
    model.to(device=device, dtype=torch.float32)
    return model, tokenizer, device, audit


def encode_texts(model, tokenizer, device, texts, batch_size, max_length):
    import torch
    import torch.nn.functional as functional
    import numpy as np

    require(texts and batch_size > 0, "No input texts or invalid batch size")
    require(all(isinstance(text, str) and text.strip() for text in texts),
            "Every referenced case needs nonempty raw_text")
    require(2 <= max_length <= model.config.max_position_embeddings,
            "Token budget exceeds model position limit")
    require(not model.training, "Encoder must remain in evaluation mode")
    vectors, lengths = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True,
                              truncation=True, max_length=max_length, return_tensors="pt")
            require(bool((batch["input_ids"][:, 0] == tokenizer.cls_token_id).all()),
                    "First token must be CLS")
            lengths.extend(batch["attention_mask"].sum(dim=1).tolist())
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state[:, 0, :].float()
            require(bool(torch.isfinite(hidden).all()), "Nonfinite encoder representation")
            require(bool((torch.linalg.vector_norm(hidden, dim=1) > 1e-12).all()),
                    "Zero encoder representation")
            normalized = functional.normalize(hidden, p=2, dim=1)
            vectors.append(normalized.cpu().numpy())
            if len(texts) > batch_size:
                print(f"Encoded {min(start + batch_size, len(texts))}/{len(texts)} cases",
                      flush=True)
    return np.concatenate(vectors), lengths
