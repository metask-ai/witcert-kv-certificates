# -*- coding: utf-8 -*-
"""P41(H200 战役 P0-2):Runtime-Certified 完整系统复现 + 同框对比。

按 arXiv:2605.20868(Dean Calver)论文描述复现其完整系统(无公开代码,复现依据
experiments/p41_rc_spec_notes.md,逐条对页):
  · Tier-1 VRAM:per-channel per-block INT8 keys(B=16,post-RoPE)+ per-group
    INT4 values(g=16)+ 逐块 η_b/v_b 注记;尾部不满块 FP16;
  · Tier-2 CPU pinned RAM:FP16 K/V 原件(真页入,真 PCIe 流量);
  · 两遍流水线:Phase1 INT8 scoring → 自适应 top-K*(τ_cov=0.995, clamp[2,128])
    → 页入 FP16 keys → Phase2 mask-gated 混精度 attend(FP32 累加);
  · 值提升:ρ̂_b·η_b > v_tol=0.05 → 页入 FP16 values;
  · Rung3 ranking-consistency(r=1)+ 边界检查(Eq.18)→ 该 head 全 FP16 稠密重算;
  · 证书遥测:E_key ≤ 2V_max e^{3Δ} α̂_T (e^{2Δ}−1)(实现口径 e^{3Δ}),
    E_val = Σ ρ_b η_b(提升块 η=0),Δ_h = max_b ‖q‖‖σ^(b)‖/(2√d)。

忠实度偏差(如实入 JSON):
  · HF/SDPA 级复现,非寄存器级 fused kernel:质量与字节口径等价(dequant→attend),
    吞吐单列且只在我方硬件同框比较;
  · Rung1(扩大 K*)与 exploration budget 未实现(质量基准原文亦关闭后者);
  · scratch LRU 2048 块/层 实现为逐层 dict LRU;
  · LM 语料用本仓库 corpus(非 PG-19),配对 dense-vs-certified 差分口径不变。

python p41_rc_full_system.py --task lm --system rc [--ctx 8192] [--windows 8]
python p41_rc_full_system.py --task lm --system dense ...
"""
import argparse, glob, json, math, os, sys, time
from collections import OrderedDict
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

OUT = os.path.join(os.path.dirname(__file__), "out")
B_BLK = 16          # RC 块大小(token)
G_VAL = 16          # INT4 值组大小
TAU_COV = 0.995
K_MIN, K_MAX = 2, 128
V_TOL = 0.05
R_RANK = 1
EPS_G = 1e-6
SCRATCH_BLOCKS = 2048


def quant_k_int8(kb):
    """kb:[Hkv,B,D] fp32(post-RoPE)→ (int8, scale[Hkv,D], off[Hkv,D])。
    σ_c=(u−ℓ)/255, z=ℓ+128σ;退化常通道 guard。round-to-nearest 无饱和。"""
    lo = kb.amin(dim=1)                          # [Hkv,D]
    hi = kb.amax(dim=1)
    sc = ((hi - lo) / 255.0).clamp_min(1e-8)
    off = lo + 128.0 * sc
    q = torch.round((kb - off[:, None, :]) / sc[:, None, :]).clamp(-128, 127).to(torch.int8)
    return q, sc, off


def dequant_k(q, sc, off):
    return q.float() * sc[:, None, :] + off[:, None, :]


def quant_v_int4(vb):
    """vb:[Hkv,B,D] → per-group INT4(g=16,affine,codes 0..15 以 int8 存,字节账按 0.5B)。"""
    Hkv, B, D = vb.shape
    g = vb.view(Hkv, B, D // G_VAL, G_VAL)
    lo = g.amin(-1, keepdim=True)
    hi = g.amax(-1, keepdim=True)
    sc = ((hi - lo) / 15.0).clamp_min(1e-8)
    q = torch.round((g - lo) / sc).clamp(0, 15).to(torch.int8)
    vhat = (q.float() * sc + lo).view(Hkv, B, D)
    return q, sc.squeeze(-1), lo.squeeze(-1), vhat


class RCLayer:
    """一层的 RC 状态:Tier-1 GPU 量化块 + Tier-2 CPU pinned FP16 原件 +
    GPU FP16 镜像 + 已页入位图(等价于不淘汰的 scratch cache;本战役 ctx ≤32K,
    块数 ≤2048 恰在论文 scratch 容量内,LRU 淘汰不会发生,声明于忠实度注记)。"""

    def __init__(self, dev):
        self.dev = dev
        self.kq, self.ksc, self.koff = [], [], []       # 逐块 int8/scale/off
        self.vq, self.vsc, self.vlo = [], [], []
        self.vhat = []                                   # INT4 反量化缓存(GPU 常驻,等价寄存器反量化)
        self.eta, self.vmax = [], []                     # [Hkv] per block
        self.k2, self.v2 = [], []                        # Tier-2 CPU pinned FP16 [Hkv,B,D]
        self.k2s = self.v2s = None                       # 惰性堆叠 [nb,Hkv,B,D](pinned)
        self.mirror_k = self.mirror_v = None             # GPU fp16 [nb,Hkv,B,D]
        self.paged_k = self.paged_v = None               # bool [nb,Hkv]
        self.ktail = None
        self.vtail = None
        self.pagein_bytes = 0
        self.khat_cat = None

    def n_blocks(self):
        return len(self.kq)

    def append(self, k_new, v_new):
        kt = k_new if self.ktail is None else torch.cat([self.ktail, k_new], 1)
        vt = v_new if self.vtail is None else torch.cat([self.vtail, v_new], 1)
        while kt.shape[1] >= B_BLK:
            kb, kt = kt[:, :B_BLK].float(), kt[:, B_BLK:]
            vb, vt = vt[:, :B_BLK].float(), vt[:, B_BLK:]
            q, sc, off = quant_k_int8(kb)
            self.kq.append(q); self.ksc.append(sc); self.koff.append(off)
            vq, vsc, vlo, vhat = quant_v_int4(vb)
            self.vq.append(vq); self.vsc.append(vsc); self.vlo.append(vlo)
            self.vhat.append(vhat.half())
            self.eta.append((vb - vhat).norm(dim=-1).amax(-1))          # [Hkv]
            self.vmax.append(vb.norm(dim=-1).amax(-1))
            self.k2.append(kb.half().cpu().pin_memory())
            self.v2.append(vb.half().cpu().pin_memory())
            self.khat_cat = None
            self.k2s = None                              # 堆叠失效
        self.ktail = kt if kt.shape[1] else None
        self.vtail = vt if vt.shape[1] else None

    def khat_all(self):
        if self.khat_cat is None or self.khat_cat.shape[1] != self.n_blocks() * B_BLK:
            self.khat_cat = torch.cat([dequant_k(q, sc, off) for q, sc, off in
                                       zip(self.kq, self.ksc, self.koff)], dim=1).half() \
                if self.kq else None
        return self.khat_cat

    def _ensure(self):
        nb = self.n_blocks()
        Hkv, B, D = self.k2[0].shape
        if self.k2s is None or self.k2s.shape[0] != nb:
            self.k2s = torch.stack(self.k2)              # [nb,Hkv,B,D] pinned(浅拷贝合并)
            self.v2s = torch.stack(self.v2)
        if self.mirror_k is None or self.mirror_k.shape[0] != nb:
            mk = torch.zeros(nb, Hkv, B, D, dtype=torch.float16, device=self.dev)
            pv = torch.zeros(nb, Hkv, dtype=torch.bool, device=self.dev)
            if self.mirror_k is not None:
                n0 = self.mirror_k.shape[0]
                mk[:n0] = self.mirror_k; pv[:n0] = self.paged_k
                mv = torch.zeros_like(mk); pw = torch.zeros_like(pv)
                mv[:n0] = self.mirror_v; pw[:n0] = self.paged_v
            else:
                mv = torch.zeros_like(mk); pw = torch.zeros_like(pv)
            self.mirror_k, self.paged_k = mk, pv
            self.mirror_v, self.paged_v = mv, pw

    def page_in(self, need_k, need_v):
        """need_*:[nb,Hkv] bool(本步需要的 FP16 覆盖)。批量页入缺失部分。"""
        self._ensure()
        for need, mirror, paged, src in ((need_k, self.mirror_k, self.paged_k, self.k2s),
                                         (need_v, self.mirror_v, self.paged_v, self.v2s)):
            miss = need & ~paged
            if bool(miss.any()):
                idx = miss.nonzero()                     # [M,2] 单次同步
                bi, hi = idx[:, 0], idx[:, 1]
                chunk = src[bi.cpu(), hi.cpu()].to(self.dev, non_blocking=True)  # [M,B,D]
                mirror[bi, hi] = chunk
                paged |= miss
                self.pagein_bytes += chunk.numel() * 2


RC = {"layers": {}, "telemetry": None, "cfg": None}


def rc_telemetry_reset():
    RC["telemetry"] = {"kstar_sum": None, "e_key_sum": None, "e_val_sum": None,
                       "delta_sum": None, "vprom": None, "rung3": None,
                       "n_acc": 0, "blocks_scored": 0, "steps": 0}


def _acc(tel, key, val):
    tel[key] = val if tel[key] is None else tel[key] + val


def rc_attend_decode(li, q, layer):
    """单步 decode 的 RC 两遍流水线。q:[Hq,D](post-RoPE)。返回 [Hq,D] 输出。"""
    tel = RC["telemetry"]
    cfg = RC["cfg"]
    Hq, D = q.shape
    Hkv = cfg["Hkv"]
    Gq = Hq // Hkv
    sm = 1.0 / math.sqrt(D)
    nb = layer.n_blocks()
    dev = q.device

    khat = layer.khat_all()                                   # [Hkv,S_full,D] fp16
    vhat = torch.cat(layer.vhat, dim=1) if nb else None
    ktail, vtail = layer.ktail, layer.vtail

    qk = q.view(Hkv, Gq, D)
    n_full = nb * B_BLK
    if nb:
        # ---- Phase 1:INT8 scoring → 块 log-mass ----
        s1 = torch.einsum("hgd,hsd->hgs", qk.float(), khat.float()) * sm   # [Hkv,Gq,S_full]
        s1b = s1.view(Hkv, Gq, nb, B_BLK)
        mb = s1b.amax(-1)                                                   # [Hkv,Gq,nb]
        lb = mb + torch.log(torch.exp(s1b - mb[..., None]).sum(-1) + EPS_G)  # 块 log-mass
        pb = torch.softmax(lb.view(Hkv * Gq, nb), -1)                        # [Hq,nb]
        # ---- 自适应 top-K*(逐 q-head)----
        srt, idx = pb.sort(-1, descending=True)
        cum = srt.cumsum(-1)
        kstar = (cum < TAU_COV).sum(-1) + 1
        kstar = kstar.clamp(K_MIN, K_MAX).clamp(max=nb)                      # [Hq]
        _acc(tel, "kstar_sum", kstar.float().mean())
        arange = torch.arange(nb, device=dev)
        prom = torch.zeros(Hkv * Gq, nb, dtype=torch.bool, device=dev)
        prom.scatter_(1, idx, arange[None, :] < kstar[:, None])              # [Hq,nb] 促升掩码
        prom_h = prom.view(Hkv, Gq, nb)
        # ---- 值提升(局部启发式,Cor4.2;Phase-1 估计质量 × η)----
        eta = torch.stack(layer.eta, -1)                                     # [Hkv,nb]
        vprom_h = (pb.view(Hkv, Gq, nb) * eta[:, None, :]) > V_TOL           # [Hkv,Gq,nb]
        _acc(tel, "vprom", vprom_h.any(1).sum())
        # ---- 页入 FP16(真 PCIe,逐 (块, kv-head) 记账,批量)----
        layer.page_in(prom_h.any(1).T.contiguous(), vprom_h.any(1).T.contiguous())
        K_f = layer.mirror_k.permute(1, 0, 2, 3).reshape(Hkv, n_full, D)
        V_f = layer.mirror_v.permute(1, 0, 2, 3).reshape(Hkv, n_full, D)
        # ---- Phase 2:逐 q-head mask-gated 混精度 attend(FP32)----
        s_fp = torch.einsum("hgd,hsd->hgs", qk.float(), K_f.float()) * sm
        prom_tok = prom_h[..., None].expand(Hkv, Gq, nb, B_BLK).reshape(Hkv, Gq, n_full)
        vprom_tok = vprom_h[..., None].expand(Hkv, Gq, nb, B_BLK).reshape(Hkv, Gq, n_full)
        s2 = torch.where(prom_tok, s_fp, s1)                                 # [Hkv,Gq,S_full]
    else:
        s2 = prom = None

    if ktail is not None:
        s_tail = torch.einsum("hgd,hsd->hgs", qk.float(), ktail.float()) * sm
        s2 = s_tail if s2 is None else torch.cat([s2, s_tail], -1)
    a = torch.softmax(s2, -1)                                                # [Hkv,Gq,S]
    if nb:
        a_full = a[..., :n_full]
        a_v4 = a_full * (~vprom_tok).float()
        a_vf = a_full * vprom_tok.float()
        o = torch.einsum("hgs,hsd->hgd", a_v4, vhat.float()) + \
            torch.einsum("hgs,hsd->hgd", a_vf, V_f.float())
    else:
        o = torch.zeros(Hkv, Gq, D, device=dev)
    if vtail is not None:
        o = o + torch.einsum("hgs,hsd->hgd", a[..., n_full:], vtail.float())

    # ---- 证书遥测 + Rung3 ----
    if nb:
        rho = a[..., :n_full].view(Hkv, Gq, nb, B_BLK).sum(-1)               # [Hkv,Gq,nb] 实测块质量
        eta_eff = eta[:, None, :].expand(Hkv, Gq, nb).clone()
        eta_eff[vprom_h] = 0.0
        e_val = (rho * eta_eff).sum(-1)                                      # [Hkv,Gq]
        # Δ_b = Σ_c |q_c| σ_c^(b) / (2√d)(运行时紧口径);Δ_h = max_b
        sig = torch.stack(layer.ksc, 1)                                      # [Hkv,nb,D]
        delta_b = torch.einsum("hgd,hbd->hgb", qk.float().abs(), sig) / (2 * math.sqrt(D))
        delta_h = delta_b.amax(-1)                                            # [Hkv,Gq]
        vmax = torch.stack(layer.vmax, -1).amax(-1)                          # [Hkv]
        alpha_T = (pb.view(Hkv, Gq, nb) * (~prom_h).float()).sum(-1)         # INT8 估计尾质量
        e_key = 2 * vmax[:, None] * torch.exp(3 * delta_h) * alpha_T * torch.expm1(2 * delta_h)
        _acc(tel, "e_key_sum", e_key.mean())
        _acc(tel, "e_val_sum", e_val.mean())
        _acc(tel, "delta_sum", delta_h.mean())
        tel["n_acc"] += 1
        tel["blocks_scored"] += nb
        # Rung3:ranking-consistency(r=1)+ 边界检查(Eq.18)
        s2b = s2[..., :n_full].view(Hkv, Gq, nb, B_BLK)
        mb2 = s2b.amax(-1)
        lb2 = mb2 + torch.log(torch.exp(s2b - mb2[..., None]).sum(-1) + EPS_G)
        lb_f = lb2.view(Hkv * Gq, nb).masked_fill(~prom, float("-inf"))
        lb_i = lb.view(Hkv * Gq, nb)
        disagree = lb_f.argmax(-1) != lb_i.masked_fill(~prom, float("-inf")).argmax(-1)
        dh_flat = delta_h.view(-1)
        tail_max = lb_i.masked_fill(prom, float("-inf")).amax(-1)
        boundary = (tail_max + dh_flat) > lb_f.amax(-1)
        fb = disagree | boundary
        _acc(tel, "rung3", fb.sum())
        if bool(fb.any()):
            # Rung3:该 head 全 FP16 稠密重算(页入受影响 kv-head 全部块)
            m = fb.view(Hkv, Gq)
            need = m.any(1)[None, :].expand(nb, Hkv)
            layer.page_in(need, need)
            Kf = layer.mirror_k.permute(1, 0, 2, 3).reshape(Hkv, n_full, D)
            Vf = layer.mirror_v.permute(1, 0, 2, 3).reshape(Hkv, n_full, D)
            if ktail is not None:
                Kf = torch.cat([Kf, ktail], 1)
                Vf = torch.cat([Vf, vtail], 1)
            sf = torch.einsum("hgd,hsd->hgs", qk.float(), Kf.float()) * sm
            of = torch.einsum("hgs,hsd->hgd", torch.softmax(sf, -1), Vf.float())
            o = torch.where(m[..., None], of, o)
    tel["steps"] += 1
    return o.view(Hq, D)


def patch_llama(model):
    """monkeypatch 每层 self_attn.forward:prefill 走 dense SDPA(RC 协议),
    decode 走 RC 两遍流水线。"""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    cfg = model.config
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.hidden_size // Hq
    RC["cfg"] = {"Hq": Hq, "Hkv": Hkv, "D": D}
    dev = next(model.parameters()).device

    def mk_forward(mod, li):
        def fwd(hidden_states, position_embeddings=None, attention_mask=None,
                past_key_value=None, cache_position=None, **kw):
            Bb, T, _ = hidden_states.shape
            q = mod.q_proj(hidden_states).view(Bb, T, Hq, D).transpose(1, 2)
            k = mod.k_proj(hidden_states).view(Bb, T, Hkv, D).transpose(1, 2)
            v = mod.v_proj(hidden_states).view(Bb, T, Hkv, D).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            layer = RC["layers"].setdefault(li, RCLayer(dev))
            if T > 1:                                   # prefill:dense + 建 Tier1/2
                layer.append(k[0].half(), v[0].half())
                o = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True)
            else:                                       # decode:RC 流水线
                # 先并入当前 token(尾块),再 attend(自含当前位置)
                layer.append(k[0].half(), v[0].half())
                o = rc_attend_decode(li, q[0, :, 0].float(), layer).to(q.dtype)
                o = o.view(1, Hq, 1, D)
            o = o.transpose(1, 2).reshape(Bb, T, Hq * D)
            return mod.o_proj(o), None
        return fwd

    for li, lyr in enumerate(model.model.layers):
        lyr.self_attn.forward = mk_forward(lyr.self_attn, li)


def rc_reset():
    RC["layers"] = {}
    rc_telemetry_reset()


def bytes_per_token_rc(D):
    """RC Tier-1 字节账(论文 §9.7 公式,d=128,B=16,g=16):288B/tok/head。"""
    key = D + 2 * D * 4 / B_BLK                 # int8 + per-channel fp32 scale/off 摊薄
    val = D / 2 + 2 * (D / G_VAL) * 2 + 4 / B_BLK
    return key + val


def lm_eval(model, tok, files, ctx, windows, system, dev, m_pairs=16):
    """PG-19 协议形状:窗口 C,前 50% prefill,后 50% teacher-forced decode。
    system: dense(DynamicCache)/ rc(patched forward,自维护状态)/ witcert(WitCertCache)。"""
    nlls, tels = [], []
    used = 0
    skipped = 0
    from transformers import DynamicCache
    for fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(),
                  return_tensors="pt").input_ids[0]
        for off in range(0, ids.shape[0] - ctx, ctx):
            if skipped < lm_eval.woffset:
                skipped += 1
                continue
            if used >= windows:
                return nlls, tels
            w = ids[off:off + ctx].to(dev)
            half = ctx // 2
            rc_reset()
            if system == "rc":
                cache = None
            elif system == "witcert":
                from p30_e2e_decode import WitCertCache
                cache = WitCertCache(model.config.num_hidden_layers, m_pairs)
            else:
                cache = DynamicCache()
            pos = torch.arange(half, device=dev)[None]
            with torch.no_grad():
                # prefill(tokens 0..half-1);末位 logits 预测 w[half]
                if cache is None:
                    out = model(w[None, :half], position_ids=pos, use_cache=False)
                else:
                    out = model(w[None, :half], position_ids=pos,
                                past_key_values=cache, use_cache=True)
                nll = -float(out.logits[0, -1].float().log_softmax(-1)[w[half]])
                cnt = 1
                for t in range(half + 1, ctx):
                    pid = torch.tensor([[t - 1]], device=dev)
                    if cache is None:
                        out = model(w[None, t - 1:t], position_ids=pid, use_cache=False)
                    else:
                        out = model(w[None, t - 1:t], position_ids=pid,
                                    past_key_values=cache, use_cache=True)
                    nll += -float(out.logits[0, -1].float().log_softmax(-1)[w[t]])
                    cnt += 1
            nlls.append(nll / cnt)
            if system == "rc":
                t_ = RC["telemetry"]
                pg = sum(l.pagein_bytes for l in RC["layers"].values())
                n_ = max(1, t_["n_acc"])
                g = lambda k: float(t_[k]) / n_ if t_[k] is not None else 0.0
                tels.append({"kstar": g("kstar_sum"), "e_key": g("e_key_sum"),
                             "e_val": g("e_val_sum"), "delta_h": g("delta_sum"),
                             "rung3": int(t_["rung3"]) if t_["rung3"] is not None else 0,
                             "vprom": int(t_["vprom"]) if t_["vprom"] is not None else 0,
                             "pagein_mb": pg / 1e6, "steps": t_["steps"]})
            elif system == "witcert":
                cfgm = model.config
                S_tot = ctx
                fp16b = cache.fp16_bytes(S_tot, cfgm.num_key_value_heads,
                                         cfgm.hidden_size // cfgm.num_attention_heads)
                tels.append({"cache_bytes": cache.cache_bytes(), "fp16_bytes": fp16b,
                             "saving_pct": (1 - cache.cache_bytes() / fp16b) * 100})
            used += 1
            print(f"  window {used}/{windows} ppl={math.exp(nlls[-1]):.3f}", flush=True)
    return nlls, tels


lm_eval.woffset = 0


RULER_ARROW = os.path.expanduser(
    "~/.cache/huggingface/datasets/simonjegou___ruler/default-b6ff9b1c45f23964/"
    "0.0.0/24adceac8a0e6532936e8d721cd9e9084d2e4686/ruler-test.arrow")
RULER_TASKS = ("niah_single_2", "niah_multikey_1", "niah_multivalue",
               "niah_multiquery", "vt", "cwe", "fwe")   # RC 论文 7 子任务对应集


def ruler_eval(model, tok, system, dev, per_task, shard, nshards, m_pairs=16):
    """RULER-4096(simonjegou/ruler):贪心生成 + 大小写不敏感子串匹配(RC §8 协议)。"""
    import ast
    from datasets import Dataset
    from transformers import DynamicCache
    ds = Dataset.from_file(RULER_ARROW)
    rows = []
    sel = []
    for t in RULER_TASKS:
        idxs = [i for i, x in enumerate(ds["task"]) if x == t][:per_task]
        sel += idxs
    sel = [i for j, i in enumerate(sel) if j % nshards == shard]
    for j, i in enumerate(sel):
        r = ds[i]
        prompt = r["context"] + "\n\n" + r["question"] + "\n" + r["answer_prefix"]
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        mnt = int(r["max_new_tokens"])
        rc_reset()
        cache = None
        if system == "witcert":
            from p30_e2e_decode import WitCertCache
            cache = WitCertCache(model.config.num_hidden_layers, m_pairs)
        elif system == "dense":
            cache = DynamicCache()
        Sp = ids.shape[1]
        toks = []
        with torch.no_grad():
            pos = torch.arange(Sp, device=dev)[None]
            if cache is None:
                out = model(ids, position_ids=pos, use_cache=False)
            else:
                out = model(ids, position_ids=pos, past_key_values=cache, use_cache=True)
            for step in range(mnt):
                nt = int(out.logits[0, -1].argmax(-1))
                toks.append(nt)
                if nt == tok.eos_token_id:
                    break
                pid = torch.tensor([[Sp + step]], device=dev)
                cur = torch.tensor([[nt]], device=dev)
                if cache is None:
                    out = model(cur, position_ids=pid, use_cache=False)
                else:
                    out = model(cur, position_ids=pid, past_key_values=cache, use_cache=True)
        gen = tok.decode(toks, skip_special_tokens=True)
        if isinstance(r["answer"], (list, tuple)):
            answers = list(r["answer"])
        else:
            try:
                answers = ast.literal_eval(r["answer"])
            except Exception:
                answers = [r["answer"]]
        score = sum(1 for a in answers if str(a).lower() in gen.lower()) / max(1, len(answers))
        row = {"task": r["task"], "idx": i, "score": score, "prefill": Sp,
               "gen_head": gen[:120]}
        if system == "rc":
            t_ = RC["telemetry"]
            row["pagein_mb"] = sum(l.pagein_bytes for l in RC["layers"].values()) / 1e6
            row["rung3"] = int(t_["rung3"]) if t_["rung3"] is not None else 0
        rows.append(row)
        del cache
        torch.cuda.empty_cache()
        print(f"[{shard}] {j+1}/{len(sel)} {r['task']} score={score:.2f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Meta-Llama-3.1-8B"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--task", choices=["lm", "ruler"], default="lm")
    ap.add_argument("--system", choices=["rc", "dense", "witcert"], default="rc")
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--per-task", type=int, default=25)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--woffset", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    lm_eval.woffset = args.woffset
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(DEV).eval()
    if args.system == "rc":
        patch_llama(model)
    rc_reset()

    D = model.config.hidden_size // model.config.num_attention_heads
    t0 = time.time()
    if args.task == "lm":
        files = sorted(glob.glob(os.path.join(args.corpus, "natural", "*")))
        nlls, tels = lm_eval(model, tok, files, args.ctx, args.windows,
                             args.system, DEV, m_pairs=args.m)
        body = {"ctx": args.ctx, "windows": len(nlls),
                "ppl_per_window": [math.exp(x) for x in nlls],
                "ppl_mean": math.exp(sum(nlls) / len(nlls)), "telemetry": tels}
        head = f"ppl {body['ppl_mean']:.3f}"
        fn = f"p41_{args.system}_lm_{args.ctx}{args.tag}.json"
    else:
        rows = ruler_eval(model, tok, args.system, DEV, args.per_task,
                          args.shard, args.nshards, m_pairs=args.m)
        agg = {}
        for r in rows:
            agg.setdefault(r["task"], []).append(r["score"])
        body = {"per_task": {k: sum(v) / len(v) for k, v in agg.items()},
                "mean": sum(r["score"] for r in rows) / max(1, len(rows)),
                "n": len(rows), "rows": rows}
        head = f"ruler mean {body['mean']:.3f} (n={body['n']})"
        fn = f"p41_{args.system}_ruler_s{args.shard}{args.tag}.json"
    dt = time.time() - t0
    res = {"system": args.system, "task": args.task, "wall_s": dt,
           "tier1_bytes_per_tok_head": bytes_per_token_rc(D),
           "fp16_bytes_per_tok_head": 4 * D,
           "policy": {"tau_cov": TAU_COV, "k_min": K_MIN, "k_max": K_MAX,
                      "v_tol": V_TOL, "r": R_RANK, "B": B_BLK, "g": G_VAL},
           "fidelity_notes": "HF/SDPA 级复现(dequant→attend);Rung1/exploration 未实现;"
                             "模型权重 bf16 非 bitsandbytes-int8;LM 语料为本仓库 corpus 非 "
                             "PG-19;RULER 为 simonjegou/ruler 4096(非原文自产 8K-128K);"
                             "scratch 为不淘汰位图镜像(块数≤2048 时与论文 LRU 等价);"
                             "吞吐仅同框可比",
           **body}
    json.dump(res, open(os.path.join(OUT, fn), "w"), ensure_ascii=False, indent=1)
    print(f"=== P41 {args.system} {args.task}: {head}, {dt:.0f}s → {fn}")


if __name__ == "__main__":
    main()
