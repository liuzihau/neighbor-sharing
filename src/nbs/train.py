"""Single-GPU trainer for every Stage-1 arm.

    python -m nbs.train --arm enp --data owt --seed 1 --out runs/stage1a/enp-s1

* One process, one GPU, gradient accumulation over ``global_batch /
  micro_batch`` micro-batches (no DDP).
* Common random numbers: the rows, times, masks and self-conditioning coins of
  update n are functions of (seed, n) only, drawn for the whole global batch,
  so every arm with the same seed sees the same data, times and masks whatever
  its micro-batch size, and a resumed run repeats the uninterrupted one. Only
  the dropout stream is keyed by (seed, n, micro-batch), so all arms of a
  stage use one micro-batch size (``configs/stages``).
* Model init is keyed by the seed alone, before the auxiliary is built, so all
  arms of a seed start from the same trunk.
* Checkpoints: ``checkpoints/step-XXXXXXX.pt`` (stripped: raw fp32 trunk, bf16
  auxiliary, EMA if requested), ``checkpoints/full-XXXXXXX.pt`` (for
  continuation), and a rolling ``last.pt`` (deleted on completion). Retention:
  during training only the newest ``checkpoint.keep`` updates stay in
  ``checkpoints/`` (step and full files of one update count as one); on
  completion only the newest ``checkpoint.keep_final``. A failed save removes
  its partial file.
* Outputs: ``config.yaml``, ``metrics.jsonl`` (train), ``valid.jsonl``,
  ``attribution.jsonl`` (if enabled), ``complete.json``.
"""
import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from .aux import build_aux, neighbor_counts
from .config import ROOT, compose, dump, load_yaml
from .data import Prefetcher, TrainStream, read_meta
from .diffusion import cuda_generator, main_loss, mix_seed, sample_t
from .model import DiT


def code_version(update, compiled):
    """Commit, uncommitted changes, library versions and device, recorded at every (re)start."""
    import subprocess
    record = {"update": int(update), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "compile": compiled,
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    try:
        record["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], check=True,
                                          capture_output=True, text=True).stdout.strip()
        record["dirty"] = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src",
                                               "configs"], check=True, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        record["commit"] = None
    return record

CONFIG_KEYS_FREE = {("train", "steps"), ("train", "checkpoint"), ("train", "log_every"), ("train", "val_every"),
                    ("train", "loader_threads"), ("train", "compile"), ("train", "micro_batch"), ("eval",)}


# ----------------------------------------------------------------------------
def data_root(cfg):
    root = Path(os.environ.get("NBS_DATA_ROOT", "")) / cfg["data"]["root"] if os.environ.get("NBS_DATA_ROOT") \
        else Path(cfg["data"]["root"])
    return root if root.is_absolute() else ROOT / root


def build_model(cfg, device):
    """Trunk (seeded by ``seed``) and auxiliary (seeded separately), on ``device``."""
    data, model_cfg = cfg["data"], cfg["model"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(mix_seed(cfg["seed"], "init"))
        model = DiT(data["vocab_size"], data["mask_id"], dim=model_cfg["dim"], heads=model_cfg["heads"],
                    blocks=model_cfg["blocks"], cond_dim=model_cfg["cond_dim"], dropout=model_cfg["dropout"],
                    carry=cfg["carry"]["kind"] == "final")
        torch.manual_seed(mix_seed(cfg["seed"], "aux-init"))
        aux = build_aux(cfg["aux"], model_cfg, data["vocab_size"])
    model.to(device)
    if aux is not None:
        aux.to(device)
    return model, aux


class EMA:
    """BD3 EMA: decay_n = min(decay, (1 + n) / (10 + n)) with n counted from 1."""

    def __init__(self, params, decay):
        self.decay, self.updates = float(decay), 0
        self.shadow = [p.detach().clone().float() for p in params]

    @torch.no_grad()
    def update(self, params):
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in params], 1.0 - decay)

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay, self.updates = state["decay"], state["updates"]
        for target, source in zip(self.shadow, state["shadow"]):
            target.copy_(source)

    def copy_to(self, model):
        with torch.no_grad():
            for p, s in zip(model.parameters(), self.shadow):
                p.copy_(s)


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)   # a full disk must not also keep the partial file
        raise


CHECKPOINT_FILE = re.compile(r"(step|full)-(\d+)\.pt$")


def prune_checkpoints(directory, keep, dry_run=False, tmp_min_age=0.0):
    """Delete all but the newest ``keep`` updates in ``directory`` (step-* and full-* files of one update
    count as one checkpoint) and partial ``*.pt.tmp`` files older than ``tmp_min_age`` seconds.
    ``keep`` None or <= 0 keeps every checkpoint. Returns the (would-be) removed paths."""
    directory = Path(directory)
    if not directory.exists():
        return []
    removed = [tmp for tmp in sorted(directory.glob("*.pt.tmp")) if time.time() - tmp.stat().st_mtime >= tmp_min_age]
    if keep is not None and int(keep) > 0:
        groups = {}
        for path in directory.iterdir():
            match = CHECKPOINT_FILE.match(path.name)
            if match:
                groups.setdefault(int(match.group(2)), []).append(path)
        removed += [path for update in sorted(groups)[:-int(keep)] for path in sorted(groups[update])]
    if not dry_run:
        for path in removed:
            path.unlink(missing_ok=True)
    return removed


def lr_at(cfg, update):
    train = cfg["train"]
    return train["lr"] * min(1.0, update / train["warmup"]) if train["warmup"] else train["lr"]


def config_mismatch(stored, current, prefix=()):
    """Keys whose values differ, ignoring keys that may change on continuation."""
    out = []
    for key in set(stored) | set(current):
        path = prefix + (key,)
        if any(path[:len(free)] == free for free in CONFIG_KEYS_FREE):
            continue
        a, b = stored.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += config_mismatch(a, b, path)
        elif a != b:
            out.append(".".join(map(str, path)))
    return out


# ----------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg, out, device="cuda"):
        self.cfg, self.out, self.device = cfg, Path(out), torch.device(device)
        self.train_cfg = cfg["train"]
        self.data_cfg = cfg["data"]
        self.L = int(self.data_cfg["seq_len"])
        self.boundary = list(self.data_cfg["boundary_ids"])
        root = data_root(cfg)
        meta = read_meta(root)
        if int(meta["seq_len"]) != self.L or int(meta["vocab_size"]) != int(self.data_cfg["vocab_size"]):
            raise ValueError(f"data at {root} does not match the config (seq_len/vocab)")
        self.root = root
        self.stream = TrainStream(root / "train.bin", self.L, self.train_cfg["global_batch"], cfg["seed"])
        self.model, self.aux = build_model(cfg, self.device)
        self.trunk_params = list(self.model.parameters())
        self.aux_params = list(self.aux.parameters()) if self.aux is not None else []
        self.params = self.trunk_params + self.aux_params
        t = self.train_cfg
        self.optimizer = torch.optim.AdamW(self.params, lr=t["lr"], betas=tuple(t["betas"]), eps=t["adam_eps"],
                                           weight_decay=t["weight_decay"], fused=self.device.type == "cuda")
        self.ema = EMA(self.trunk_params, t["ema"])
        self.update = 0
        self.attribution = None
        attr = t.get("attribution", {})
        if attr.get("enabled"):
            from .attribution import ShadowAttribution
            self.attribution = ShadowAttribution(self, attr)
        if t.get("compile"):
            # The shadow-moment attribution runs two backward passes over one forward
            # (retain_graph), which compiled backward graphs with donated buffers refuse.
            from torch._functorch import config as functorch_config
            functorch_config.donated_buffer = False
            for block in self.model.blocks:
                block.compile()
            if self.aux is not None and hasattr(self.aux, "blocks"):
                for block in self.aux.blocks.values():
                    block.compile()
        self.valid = None
        self._prefetch, self._prefetch_iter = None, None

    # ------------------------------------------------------------------
    def state(self, full):
        state = {"update": self.update, "config": self.cfg,
                 "model": {k: v.detach().float().cpu() for k, v in self.model.state_dict().items()}}
        if self.aux is not None:
            dtype = torch.float32 if full else torch.bfloat16
            state["aux"] = {k: v.detach().to(dtype).cpu() for k, v in self.aux.state_dict().items()}
        if full:
            state["optimizer"] = self.optimizer.state_dict()
            state["ema"] = self.ema.state_dict()
            if self.attribution is not None:
                state["attribution"] = self.attribution.state_dict()
        return state

    def load(self, state):
        self.model.load_state_dict(state["model"])
        if self.aux is not None:
            self.aux.load_state_dict(state["aux"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.ema.load_state_dict(state["ema"])
        if self.attribution is not None and "attribution" in state:
            self.attribution.load_state_dict(state["attribution"])
        self.update = int(state["update"])

    def save_checkpoints(self):
        ck = self.train_cfg["checkpoint"]
        u = self.update
        directory = self.out / "checkpoints"
        directory.mkdir(exist_ok=True)
        if u in set(ck.get("full", [])):
            atomic_save(self.state(full=True), directory / f"full-{u:07d}.pt")
        if u in set(ck.get("save", [])) | set(ck.get("ema", [])):
            state = self.state(full=False)
            if u in set(ck.get("ema", [])):
                state["ema"] = [s.detach().cpu() for s in self.ema.shadow]
            atomic_save(state, directory / f"step-{u:07d}.pt")
        prune_checkpoints(directory, ck.get("keep", 3))
        every = ck.get("last_every", 0)
        if every and u % every == 0 and u < self.train_cfg["steps"]:
            atomic_save(self.state(full=True), self.out / "last.pt")

    def resume(self):
        candidates = []
        if (self.out / "last.pt").exists():
            candidates.append(self.out / "last.pt")
        candidates += sorted((self.out / "checkpoints").glob("full-*.pt"), reverse=True) \
            if (self.out / "checkpoints").exists() else []
        best = None
        for path in candidates:
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state["update"] <= self.train_cfg["steps"] and (best is None or state["update"] > best["update"]):
                best = state
        if best is None:
            return False
        bad = config_mismatch(best["config"], self.cfg)
        if bad:
            raise RuntimeError(f"cannot resume {self.out}: config differs at {bad}")
        self.load(best)
        print(f"[train] resumed {self.out} at update {self.update}", flush=True)
        return True

    # ------------------------------------------------------------------
    def update_noise(self, update):
        """Times, masks and self-conditioning coins for all rows of update n.

        Keyed by (seed, update) only and drawn for the whole global batch, so the
        pairing between arms does not depend on the micro-batch size. The
        antithetic (low-discrepancy) t covers the global batch."""
        cfg, diffusion = self.cfg, self.cfg["diffusion"]
        rows = self.train_cfg["global_batch"]
        generator = cuda_generator(self.device, mix_seed(cfg["seed"], "noise", update))
        t = sample_t(rows, generator, self.device, diffusion["eps"], diffusion["antithetic"])
        masked = torch.rand((rows, self.L), device=self.device, generator=generator) <= t[:, None]
        if diffusion["ignore_first"]:
            masked[:, 0] = False
        coin = None
        if cfg["carry"]["kind"] == "final":
            coin = torch.rand(rows, device=self.device, generator=generator) < cfg["carry"]["self_condition"]
        return t, masked, coin

    def micro_losses(self, ids, update, micro, t, masked, coin=None):
        """Forward one micro-batch. Returns (main_sum, aux_total, stats, extra_sum or None, denominator).

        main_sum is the unnormalized main NELBO sum; aux_total is already divided by
        the denominator B*L and weighted. For S3 with attribution, ``extra_sum`` is
        the reweighting part (kept separate so it can be attributed).
        T0: rows whose coin is set get the detached first pass on the same input as
        their carry (Loopholing self-conditioning); the others get the cold (zero) carry."""
        cfg = self.cfg
        noisy = torch.where(masked, torch.full_like(ids, self.data_cfg["mask_id"]), ids)
        # dropout is the only stream that depends on the micro-batch layout
        torch.cuda.manual_seed(mix_seed(cfg["seed"], "dropout", update, micro))
        denominator = ids.numel()
        carry_state = None
        if cfg["carry"]["kind"] == "final" and bool(coin.any()):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                carry_state = self.model.trunk(noisy)[0].detach()
            carry_state = carry_state * coin[:, None, None].to(carry_state.dtype)
            # the no-grad pass cached bf16 weight casts without autograd history
            torch.clear_autocast_cache()
        capture = (self.aux.layer,) if self.aux is not None else ()
        stats = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, captured, c = self.model.trunk(noisy, carry_state, capture=capture)
            aux_kind = cfg["aux"]["kind"]
            extra = None
            weight = None
            if aux_kind == "reweight":
                counts = neighbor_counts(ids, masked, self.boundary, cfg["aux"]["offsets"])
                if self.attribution is not None:
                    extra = main_loss(self.model, h, c, ids, masked, t, cfg["aux"]["weight"] * counts)
                else:
                    weight = 1.0 + cfg["aux"]["weight"] * counts
            main = main_loss(self.model, h, c, ids, masked, t, weight)
            aux_total = None
            if self.aux is not None:
                rope = self.model.rope(self.L, self.device)
                aux_total, stats = self.aux.loss(captured[self.aux.layer], c, ids, masked, t, denominator,
                                                 self.boundary, self.data_cfg["mask_id"], rope=rope)
        torch.clear_autocast_cache()
        stats["masked"] = masked.sum().float()
        return main, aux_total, stats, extra, denominator

    def train_step(self):
        t = self.train_cfg
        micro, n_micro = t["micro_batch"], t["global_batch"] // t["micro_batch"]
        update = self.update
        batch = self.batch_for(update)
        self.model.train()
        if self.aux is not None:
            self.aux.train()
        attributing = self.attribution is not None
        if attributing:
            self.attribution.begin()
        totals = {}
        t_all, masked_all, coin_all = self.update_noise(update)
        for m in range(n_micro):
            ids = batch[m * micro:(m + 1) * micro].to(self.device, non_blocking=True)
            part = slice(m * micro, (m + 1) * micro)
            main, aux_total, stats, extra, denominator = self.micro_losses(
                ids, update, m, t_all[part], masked_all[part], None if coin_all is None else coin_all[part])
            main_term = main / denominator / n_micro
            aux_term = None
            if aux_total is not None:
                aux_term = aux_total / n_micro
            elif extra is not None:
                aux_term = extra / denominator / n_micro
            if attributing:
                self.attribution.backward(main_term, aux_term)
            else:
                (main_term if aux_term is None else main_term + aux_term).backward()
            totals["main"] = totals.get("main", 0) + main_term.detach()
            if aux_term is not None:
                totals["aux"] = totals.get("aux", 0) + aux_term.detach()
            for key, value in stats.items():
                totals[key] = totals.get(key, 0) + value.detach() / (n_micro if key.startswith("aux") else 1)
        if attributing:
            self.attribution.combine()
        lr = lr_at(self.cfg, update)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, t["clip"])
        if attributing:
            self.attribution.before_step(update, lr, grad_norm)
        measure = (update + 1) % t["log_every"] == 0
        if measure:   # update RMS relative to the weights (trunk), measured at logged updates
            before = [p.detach().clone() for p in self.trunk_params]
        self.optimizer.step()
        if measure:
            delta = torch._foreach_sub([p.detach() for p in self.trunk_params], before)
            num = torch.stack([d.pow(2).sum() for d in delta]).sum()
            den = torch.stack([p.detach().pow(2).sum() for p in self.trunk_params]).sum()
            totals["update_rms_rel"] = (num / den).sqrt()
            del before, delta
        if attributing:
            self.attribution.after_step(update)
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update(self.trunk_params)
        self.update += 1
        totals["grad_norm"] = grad_norm.detach()
        totals["clipped"] = (grad_norm > t["clip"]).float()
        totals["lr"] = lr
        return totals

    def batch_for(self, update):
        if self._prefetch is not None:
            got, batch = next(self._prefetch_iter)
            assert got == update, (got, update)
            return batch
        return self.stream.batch(update)

    # ------------------------------------------------------------------
    def validate(self):
        from .evaluate import nelbo
        if self.valid is None:
            from .data import validation_rows
            self.valid = validation_rows(self.root / self.data_cfg.get("valid_file", "valid.bin"), self.L,
                                         self.train_cfg["val_examples"], self.cfg["eval"]["seed"])
        record = {"update": self.update}
        raw = nelbo(self.model, self.valid, self.cfg, batch=self.train_cfg["val_batch"])
        record["raw"], record["raw_mc_se"] = raw["nelbo"], raw["mc_se"]
        ema_model = copy.deepcopy(self.model)
        self.ema.copy_to(ema_model)
        ema = nelbo(ema_model, self.valid, self.cfg, batch=self.train_cfg["val_batch"])
        record["ema"], record["ema_mc_se"] = ema["nelbo"], ema["mc_se"]
        record["raw_bins"] = raw["bins"]["per_token"]
        del ema_model
        torch.cuda.empty_cache()
        return record

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        complete = self.out / "complete.json"
        steps = int(self.train_cfg["steps"])
        if complete.exists() and json.loads(complete.read_text()).get("update", -1) >= steps:
            print(f"[train] {self.out} already complete at {steps}", flush=True)
            return json.loads(complete.read_text())
        if (self.out / "config.yaml").exists():
            bad = config_mismatch(load_yaml(self.out / "config.yaml"), self.cfg)
            if bad:
                raise RuntimeError(f"{self.out}/config.yaml differs from this run at {bad}")
        self.resume()
        dump(self.cfg, self.out / "config.yaml")
        with open(self.out / "code.jsonl", "a") as handle:
            handle.write(json.dumps(code_version(self.update, bool(self.train_cfg.get("compile")))) + "\n")
        for name in ("metrics.jsonl", "valid.jsonl", "attribution.jsonl"):
            path = self.out / name
            # Drop records the resumed run will write again. Metrics carry the update count
            # after the step and validation the count it ran at; an attribution record carries
            # the index of the step it scored (the step from n to n + 1), so the record
            # stamped with the resumed update itself is redone too.
            limit = self.update - 1 if name == "attribution.jsonl" else self.update
            if path.exists():
                keep = [line for line in path.read_text().splitlines()
                        if line and json.loads(line).get("update", 0) <= limit]
                path.write_text("".join(line + "\n" for line in keep))
        threads = int(self.train_cfg.get("loader_threads", 0))
        self._prefetch = Prefetcher(self.stream, self.update, steps, depth=2) if threads else None
        self._prefetch_iter = iter(self._prefetch) if self._prefetch else None
        log_every, val_every = self.train_cfg["log_every"], self.train_cfg["val_every"]
        tokens = self.train_cfg["global_batch"] * self.L
        metrics = open(self.out / "metrics.jsonl", "a")
        valid_log = open(self.out / "valid.jsonl", "a")
        if self.update == 0 and val_every:
            record = self.validate()
            valid_log.write(json.dumps(record) + "\n")
            valid_log.flush()
        start, last_time = time.time(), time.time()
        clipped = 0.0
        while self.update < steps:
            totals = self.train_step()
            clipped += float(totals.pop("clipped"))
            if self.update % log_every == 0 or self.update == steps:
                torch.cuda.synchronize()
                now = time.time()
                record = {"update": self.update}
                for key, value in totals.items():
                    record[key] = float(value) if torch.is_tensor(value) else value
                record["loss"] = record["main"] + record.get("aux", 0.0)
                record["tok_s"] = tokens * log_every / max(now - last_time, 1e-9)
                record["elapsed_h"] = (now - start) / 3600
                record["mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                record["clip_rate"] = clipped / log_every
                clipped = 0.0
                last_time = now
                if not math.isfinite(record["loss"]):
                    raise FloatingPointError(f"non-finite loss at update {self.update}: {record}")
                metrics.write(json.dumps(record) + "\n")
                metrics.flush()
                print(f"[train] {self.out.name} u={self.update} loss={record['loss']:.4f} "
                      f"main={record['main']:.4f} gn={record['grad_norm']:.3f} tok/s={record['tok_s']:.0f}",
                      flush=True)
            if val_every and (self.update % val_every == 0 or self.update == steps):
                record = self.validate()
                valid_log.write(json.dumps(record) + "\n")
                valid_log.flush()
                print(f"[valid] {self.out.name} u={self.update} raw={record['raw']:.4f} ema={record['ema']:.4f}",
                      flush=True)
            self.save_checkpoints()
            if self.attribution is not None:
                self.attribution.flush(self.out / "attribution.jsonl")
        metrics.close()
        valid_log.close()
        result = {"update": self.update, "arm": self.cfg.get("arm"), "seed": self.cfg["seed"],
                  "hours": (time.time() - start) / 3600}
        lines = (self.out / "valid.jsonl").read_text().splitlines()
        if lines:
            result["valid"] = json.loads(lines[-1])
        complete.write_text(json.dumps(result, indent=2))
        if (self.out / "last.pt").exists():
            (self.out / "last.pt").unlink()
        prune_checkpoints(self.out / "checkpoints", self.train_cfg["checkpoint"].get("keep_final", 1))
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--data", default="owt")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", action="append", default=[], help="override, e.g. train.steps=200")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    extra = {"seed": args.seed} if args.seed is not None else None
    cfg = compose(args.arm, args.data, args.set, extra)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    Trainer(cfg, args.out, args.device).run()


if __name__ == "__main__":
    main()
