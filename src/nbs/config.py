"""Plain-dict YAML configs: base <- data <- arm <- --set overrides."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def parse_value(text):
    return yaml.safe_load(text)


def set_path(cfg, dotted, value):
    node = cfg
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def compose(arm="a0", data="owt", overrides=(), extra=None):
    cfg = load_yaml(CONFIGS / "base.yaml")
    cfg = merge(cfg, {"data": load_yaml(CONFIGS / "data" / f"{data}.yaml")})
    arm_cfg = load_yaml(CONFIGS / "arms" / f"{arm}.yaml")
    cfg = merge(cfg, arm_cfg)
    cfg["arm"] = arm
    if extra:
        cfg = merge(cfg, extra)
    for item in overrides:
        key, _, value = item.partition("=")
        set_path(cfg, key.strip(), parse_value(value))
    validate(cfg)
    return cfg


def validate(cfg):
    train = cfg["train"]
    if train["global_batch"] % train["micro_batch"]:
        raise ValueError("train.global_batch must be a multiple of train.micro_batch")
    if cfg["aux"].get("kind", "none") not in ("none", "pair", "block", "reweight"):
        raise ValueError("aux.kind must be none, pair, block or reweight")
    if cfg["carry"].get("kind", "none") not in ("none", "final"):
        raise ValueError("carry.kind must be none or final")
    return cfg


def dump(cfg, path):
    with open(path, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
