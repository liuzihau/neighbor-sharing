"""Convert an old dcache/BD3 Lightning checkpoint (our own runs) into the new format.

    python -m nbs.convert OLD.ckpt NEW.pt [--arm a0|t0|enp] [--data owt]

The old file is a full Lightning checkpoint written by our own trainer, so it is
loaded with ``weights_only=False``; that needs the old code importable
(``PYTHONPATH=<dc-test>/src:<dc-test>/third_party/bd3``). Never point this at a
downloaded file.

Mapping (``backbone.`` prefix dropped):
  vocab_embed.embedding                -> embed
  sigma_map.mlp.{0,2}                  -> sigma_map.mlp.{0,2}
  blocks.N.*                           -> blocks.N.*   (same names)
  output_layer.norm_final.weight       -> norm_final.weight
  output_layer.adaLN_modulation        -> final_modulation
  output_layer.linear                  -> out
  dcache_memory.final_state.norm       -> carry_norm                 (T0)
  dcache_neighbor.branches.k.*         -> aux.branches[offset_k].*   (ENP, pair_mlp)
  dcache_neighbor.projections.k        -> aux.branches[offset_k].head (ENP) / aux.heads[offset_k] (BNP)
  dcache_neighbor.branches.k.0.*       -> aux.blocks[offset_k].*     (BNP, one private block)
  dcache_neighbor.norms.k.{norm,modulation} -> aux.norms / aux.modulations (BNP)
The EMA shadow list follows the old state-dict parameter order (buffers and
``_extra_state`` excluded); only trunk entries are kept.
"""
import argparse

import torch

from .config import compose


def map_key(key, offsets):
    key = key[len("backbone."):] if key.startswith("backbone.") else key
    if key.endswith("inv_freq") or key.endswith("_extra_state"):
        return None, None
    if key == "vocab_embed.embedding":
        return "model", "embed"
    if key.startswith("sigma_map.") or key.startswith("blocks."):
        return "model", key
    if key.startswith("output_layer."):
        rest = key[len("output_layer."):]
        if rest.startswith("norm_final."):
            return "model", rest
        if rest.startswith("adaLN_modulation."):
            return "model", "final_modulation." + rest[len("adaLN_modulation."):]
        if rest.startswith("linear."):
            return "model", "out." + rest[len("linear."):]
    if key.startswith("dcache_memory.final_state.norm."):
        return "model", "carry_norm." + key.rsplit(".", 1)[1]
    if key.startswith("dcache_neighbor.branches.") and key.split(".")[3].isdigit():
        # block NP (BNP): branches.k.0.<block param> -> aux.blocks[offset].<param>
        _, _, index, depth, rest = key.split(".", 4)
        if depth != "0":
            raise KeyError(f"multi-block NP branch not supported: {key}")
        return "aux", f"blocks.{offsets[int(index)]}.{rest}"
    if key.startswith("dcache_neighbor.norms."):
        _, _, index, rest = key.split(".", 3)
        offset = offsets[int(index)]
        if rest == "norm.weight":
            return "aux", f"norms.{offset}.weight"
        return "aux", f"modulations.{offset}." + rest.rsplit(".", 1)[1]
    if key.startswith("dcache_neighbor.branches."):
        _, _, index, rest = key.split(".", 3)
        offset = offsets[int(index)]
        if rest == "final_norm.norm.weight":
            rest = "final_norm.weight"
        elif rest.startswith("final_norm.modulation."):
            rest = "final_modulation." + rest.rsplit(".", 1)[1]
        return "aux", f"branches.{offset}.{rest}"
    if key.startswith("dcache_neighbor.projections."):
        _, _, index, rest = key.split(".", 3)
        return "aux", f"projections.{offsets[int(index)]}.{rest}"
    raise KeyError(f"unmapped key {key}")


def convert(old_path, arm="a0", data="owt"):
    old = torch.load(old_path, map_location="cpu", weights_only=False)
    state = old["state_dict"]
    neighbor = old.get("hyper_parameters", {})
    offsets = [-1, 1]
    try:
        offsets = [int(o) for o in neighbor["config"]["neighbor"]["offsets"]]
    except (KeyError, TypeError):
        pass
    out = {"model": {}, "aux": {}}
    names = []
    for key, value in state.items():
        group, new = map_key(key, offsets)
        if group is None:
            continue
        names.append((group, new))
        out[group][new] = value.detach().float().clone()
    shadow = old["ema"]["shadow_params"]
    if len(shadow) != len(names):
        raise ValueError(f"EMA has {len(shadow)} entries, state dict has {len(names)} parameters")
    ema = {new: tensor.detach().float().clone() for (group, new), tensor in zip(names, shadow) if group == "model"}
    block = any(k.startswith("blocks.") for k in out["aux"])
    for name in [k for k in out["aux"] if k.startswith("projections.")]:
        _, offset, rest = name.split(".", 2)
        out["aux"][(f"heads.{offset}." if block else f"branches.{offset}.head.") + rest] = out["aux"].pop(name)
    cfg = compose(arm, data)
    return {"model": out["model"], "aux": out["aux"] or None, "ema_by_name": ema,
            "update": int(old["global_step"]), "config": cfg, "source": str(old_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--arm", default="a0")
    parser.add_argument("--data", default="owt")
    args = parser.parse_args(argv)
    result = convert(args.old, args.arm, args.data)
    torch.save(result, args.new)
    print(f"[convert] {args.old} -> {args.new}: {len(result['model'])} trunk tensors, "
          f"{len(result['aux'] or {})} aux tensors, EMA {len(result['ema_by_name'])}, update {result['update']}")


if __name__ == "__main__":
    main()
