"""Prop. 3: first-order attribution of an auxiliary under Adam (shadow moments).

Along the realized trajectory theta_n we keep shadow AdamW moments (m-, v-)
updated every step with the main gradient alone (clipped by its own norm, same
bias correction and learning rate). Every ``every`` updates, on a held-out batch
independent of the training batch,

    A_n = -<grad L_val(theta_n), u_n - u-_n>,

the first-order change of the main validation loss attributable to the
auxiliary (negative = the auxiliary helps). ``u_n`` is the realized update of
the trunk (theta_n - theta_{n+1}); ``u-_n`` the shadow update. With D the
realized preconditioner after the step, bc1 = 1 - beta1^(n+1),

    direct    = lr/bc1 * (1-beta1) * c_tot * g_aux / D
    clipping  = lr/bc1 * (1-beta1) * (c_tot - c_main) * g_main / D
    remainder = (u - u-) - direct - clipping   (momentum and preconditioner history)

and each part is scored against the same validation gradient. The trunk cosine
between g_main and g_aux and both norms are logged every scored step.

Cost: one extra backward per micro-batch (the auxiliary's gradient is taken
separately), about +60% step time; memory: two shadow moments, one gradient
copy and one parameter snapshot of the trunk (about 2.7 GB at 170M).
"""
import json

import numpy as np
import torch

from .diffusion import corrupt, cuda_generator, main_loss, mix_seed, sample_t


class ShadowAttribution:
    def __init__(self, trainer, cfg):
        self.trainer = trainer
        self.every = int(cfg.get("every", 100))
        self.batch = int(cfg.get("batch", 32))
        opt = trainer.train_cfg
        self.beta1, self.beta2 = opt["betas"]
        self.eps, self.clip = opt["adam_eps"], opt["clip"]
        self.trunk = trainer.trunk_params
        self.all = trainer.params
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.trunk]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.trunk]
        self.steps = 0
        self.pending = []
        self.aux_grad = None
        self.g_main = None
        self.snapshot = None

    # -- gradients -------------------------------------------------------
    def begin(self):
        self.aux_grad = [torch.zeros_like(p, dtype=torch.float32) for p in self.all]

    def backward(self, main_term, aux_term):
        if aux_term is None:
            main_term.backward()
            return
        main_term.backward(retain_graph=True)
        grads = torch.autograd.grad(aux_term, self.all, allow_unused=True)
        for buffer, grad in zip(self.aux_grad, grads):
            if grad is not None:
                buffer.add_(grad.float())

    def combine(self):
        """p.grad holds g_main (trunk); add g_aux so p.grad = g_main + g_aux."""
        self.g_main = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p)
                       for p in self.trunk]
        for p, g in zip(self.all, self.aux_grad):
            if p.grad is None:
                p.grad = g.to(p.dtype)
            else:
                p.grad.add_(g.to(p.grad.dtype))

    # -- steps -----------------------------------------------------------
    def before_step(self, update, lr, total_norm):
        """Called after clipping g_main + g_aux, before optimizer.step()."""
        main_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in self.g_main]))
        self.c_main = torch.clamp(self.clip / (main_norm + 1e-6), max=1.0)
        self.c_tot = torch.clamp(self.clip / (total_norm + 1e-6), max=1.0)
        self.main_norm, self.total_norm, self.lr = main_norm, total_norm, lr
        self.scoring = update % self.every == 0
        if self.scoring:
            self.snapshot = [p.detach().float().clone() for p in self.trunk]
            self.val_grad = self.validation_gradient(update)

    @torch.no_grad()
    def after_step(self, update):
        self.steps += 1
        n = self.steps
        bc1, bc2 = 1 - self.beta1 ** n, 1 - self.beta2 ** n
        # shadow moments on the self-clipped main gradient
        for m, v, g in zip(self.m, self.v, self.g_main):
            g = g * self.c_main
            m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
        if not self.scoring:
            self.g_main = None
            return
        state = self.trainer.optimizer.state
        record = {"update": update, "lr": self.lr, "main_norm": float(self.main_norm),
                  "total_norm": float(self.total_norm), "c_main": float(self.c_main), "c_tot": float(self.c_tot)}
        dot = {"total": 0.0, "direct": 0.0, "clipping": 0.0}
        aux_norm2, cross = 0.0, 0.0
        for p, before, m, v, g_main, g_aux, val in zip(self.trunk, self.snapshot, self.m, self.v, self.g_main,
                                                     self.aux_grad, self.val_grad):
            realized = before - p.detach().float()
            shadow = self.lr / bc1 * m / ((v / bc2).sqrt() + self.eps)
            denom = (state[p]["exp_avg_sq"].float() / bc2).sqrt() + self.eps
            direct = self.lr / bc1 * (1 - self.beta1) * self.c_tot * g_aux / denom
            clipping = self.lr / bc1 * (1 - self.beta1) * (self.c_tot - self.c_main) * g_main / denom
            dot["total"] -= float((val * (realized - shadow)).sum())
            dot["direct"] -= float((val * direct).sum())
            dot["clipping"] -= float((val * clipping).sum())
            aux_norm2 += float((g_aux * g_aux).sum())
            cross += float((g_aux * g_main).sum())
        dot["remainder"] = dot["total"] - dot["direct"] - dot["clipping"]
        record.update({f"A_{k}": value for k, value in dot.items()})
        aux_norm = aux_norm2 ** 0.5
        record["aux_norm"] = aux_norm
        record["cos_main_aux"] = cross / (aux_norm * float(self.main_norm) + 1e-12)
        self.pending.append(record)
        self.snapshot = self.val_grad = self.g_main = None

    def validation_gradient(self, update):
        """grad of the main NELBO on an independent held-out batch at theta_n (dropout off)."""
        trainer = self.trainer
        if trainer.valid is None:
            from .data import validation_rows
            trainer.valid = validation_rows(trainer.root / trainer.data_cfg.get("valid_file", "valid.bin"), trainer.L,
                                            trainer.train_cfg["val_examples"], trainer.cfg["eval"]["seed"])
        rng = np.random.default_rng(mix_seed(trainer.cfg["seed"], "attr-rows", update))
        rows = rng.choice(len(trainer.valid), size=min(self.batch, len(trainer.valid)), replace=False)
        ids = torch.from_numpy(trainer.valid[np.sort(rows)]).to(trainer.device)
        model = trainer.model
        was_training = model.training
        model.eval()
        generator = cuda_generator(trainer.device, mix_seed(trainer.cfg["seed"], "attr-noise", update))
        diffusion = trainer.cfg["diffusion"]
        t = sample_t(ids.shape[0], generator, trainer.device, diffusion["eps"], True)
        noisy, masked = corrupt(ids, t, generator, trainer.data_cfg["mask_id"], diffusion["ignore_first"])
        grads = [torch.zeros_like(p, dtype=torch.float32) for p in self.trunk]
        denominator = ids.shape[0] * (ids.shape[1] - 1)
        micro = trainer.train_cfg["micro_batch"]
        for start in range(0, ids.shape[0], micro):
            part = slice(start, start + micro)
            carry_state = None
            if trainer.cfg["carry"]["kind"] == "final":
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    carry_state = model.trunk(noisy[part])[0].detach()
                torch.clear_autocast_cache()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _, c = model.trunk(noisy[part], carry_state)
                loss = main_loss(model, h, c, ids[part], masked[part], t[part]) / denominator
            for total, g in zip(grads, torch.autograd.grad(loss, self.trunk, allow_unused=True)):
                if g is not None:
                    total.add_(g.float())
            torch.clear_autocast_cache()
        model.train(was_training)
        return grads

    # -- io --------------------------------------------------------------
    def flush(self, path):
        if not self.pending:
            return
        with open(path, "a") as handle:
            for record in self.pending:
                handle.write(json.dumps(record) + "\n")
        self.pending = []

    def state_dict(self):
        return {"m": [x.cpu() for x in self.m], "v": [x.cpu() for x in self.v], "steps": self.steps}

    def load_state_dict(self, state):
        for target, source in zip(self.m, state["m"]):
            target.copy_(source)
        for target, source in zip(self.v, state["v"]):
            target.copy_(source)
        self.steps = int(state["steps"])
