"""Loading and saving SeqFM weights: a folder (or a Hugging Face model repository) with `config.json` and
`model.safetensors`.

    model, config = load_model("init-grupa/SeqFM-25M")          # or a local folder
    save_pretrained(model, config, "out/SeqFM-25M")
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

from ._core.config import model_config_from_dict, model_config_to_dict
from ._core.model import SeqFM2

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def _files(repo_or_path: str, revision: Optional[str], token: Optional[str]) -> Tuple[str, str]:
    """The local paths of config.json and model.safetensors: from a folder, or downloaded from the Hub."""
    if os.path.isdir(repo_or_path):
        cfg, w = os.path.join(repo_or_path, CONFIG_NAME), os.path.join(repo_or_path, WEIGHTS_NAME)
        for p in (cfg, w):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"{p} not found")
        return cfg, w
    from huggingface_hub import hf_hub_download
    cfg = hf_hub_download(repo_or_path, CONFIG_NAME, revision=revision, token=token)
    w = hf_hub_download(repo_or_path, WEIGHTS_NAME, revision=revision, token=token)
    return cfg, w


def load_config(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    if config.get("model_type") != "seqfm":
        raise ValueError(f"{path}: not a SeqFM config (model_type {config.get('model_type')!r})")
    return config


def load_model(repo_or_path: str, device: Optional[str] = None, revision: Optional[str] = None,
               token: Optional[str] = None) -> Tuple[SeqFM2, Dict[str, Any]]:
    """-> (the model in eval mode on `device`, the config dict).  Every weight must load (strict)."""
    from safetensors.torch import load_file
    cfg_path, w_path = _files(repo_or_path, revision, token)
    config = load_config(cfg_path)
    model = SeqFM2(model_config_from_dict(config["model"]))
    state = load_file(w_path)
    model.load_state_dict(state, strict=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dev).eval(), config


def state_sha256(state: Dict[str, torch.Tensor]) -> str:
    """A digest of a state dict's names, shapes, dtypes and values (independent of the file format)."""
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def save_pretrained(model: SeqFM2, config: Dict[str, Any], out_dir: str) -> Dict[str, str]:
    """Write config.json and model.safetensors (every tensor its own contiguous copy) -> their paths."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
    config = dict(config, model=model_config_to_dict(model.cfg), weights_sha256=state_sha256(state))
    w = os.path.join(out_dir, WEIGHTS_NAME)
    save_file(state, w, metadata={"format": "pt"})
    c = os.path.join(out_dir, CONFIG_NAME)
    with open(c, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")
    return {"config": c, "weights": w}


def from_research_checkpoint(path: str) -> Tuple[SeqFM2, Dict[str, Any], Dict[str, Any]]:
    """A training checkpoint of SeqFM's research code (a torch file with "config" and "model") -> (model, its model
    config dict, the checkpoint's other records: step and the like).  Used once, to export the released weights."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = dict((ck.get("config") or {}).get("model") or {})
    model = SeqFM2(model_config_from_dict(mcfg))
    model.load_state_dict(ck["model"], strict=True)
    rest = {k: v for k, v in ck.items() if k in ("step", "epoch", "best", "val")
            and isinstance(v, (int, float, str, type(None)))}
    return model.eval(), mcfg, rest
