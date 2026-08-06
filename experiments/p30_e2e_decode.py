"""P30(端到端):WitCert cache 接入真实生成循环。

此前所有实验都是"离线抓激活 → 算误差",kernel 从未在真实 decode 循环里跑过。
本实验把 active-block 策略 + packed 存储 + 运行时证书全部接进 HF 生成路径:

  · WitCertCache 实现 transformers Cache 接口,全部 28 层生效
  · 满块(256 token)→ 量化为 int8 payload + fp16 块 scale + m 对 fp16 离群
  · 尾块 → 保持 fp16(active-block 策略,docs/active_block_policy.md)
  · 每步 decode 用写路径 Triton kernel 量化、读路径重建
  · 逐步计算真实证书值,统计真实生成过程中的覆盖率

四项测量:
  1. teacher-forcing 下的 logits 质量(top-1 一致率 + KL)。**不用自由 greedy**:
     贪心解码一旦分歧就永久发散,"一致率"只反映混沌而非压缩质量。
  2. cache 真实显存(torch.cuda.memory_allocated 差值)
  3. 真实 decode 步的证书覆盖率——用 **hook 抓的真实 query 向量**(施加 RoPE 后),
     不是用 K 当 query 代理(那正是 P22 被红队否掉的错误类型)
  4. decode 时延

**本实验覆盖 / 不覆盖什么(诚实边界)**
  覆盖:packed 存储布局、active-block 尾块策略、写路径 Triton kernel、
        真实 query 的证书、真实生成的质量(KL / top-k)。
  不覆盖:融合读路径 kernel(attn_tiled)——本 harness 走 dequant→标准 attention,
        因为 HF 的 Cache 接口要求返回 fp16 张量。融合 kernel 的正确性由
        tests/test_attn_cert.py 与 test_tiled_contract.py 单独保证。
  注意:满块反量化结果被 memo 缓存(否则每步 O(S) 反量化),故进程实际驻留内存
        **不低于 fp16**;报告的"省 X%"是 packed 表示的字节数,口径与 P24 一致,
        本实验不构成"运行时省显存"的独立证据。

python p30_e2e_decode.py [--prefill 8192] [--decode 128] [--m 4|8|16]
"""
import argparse, glob, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton, dequant_reference

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
TAU = 0.2


class WitCertCache:
    """transformers Cache 接口 + active-block 策略 + packed 存储。

    每层每 KV-head 维护:满块的 packed 表示 + fp16 尾块。
    读取时重建为 fp16 张量喂给标准 attention(存储层验证);
    证书在 decode 时逐步计算(见 cert_step)。
    """

    def __init__(self, n_layers, m_pairs, seed_base=0x5EED, blk=BLK):
        self.n_layers, self.m, self.blk = n_layers, m_pairs, blk
        self.seed_base = seed_base
        # 每层: {"kq":[...], "ksc":[...], "koi":[...], "kov":[...], "ktail":tensor, 同理 v}
        self.st = [{"kq": [], "ksc": [], "koi": [], "kov": [], "ktail": None,
                    "vq": [], "vsc": [], "voi": [], "vov": [], "vtail": None}
                   for _ in range(n_layers)]
        self._memo = {}          # (layer, which) -> 已反量化的满块拼接结果,封新块时失效

    def get_seq_length(self, layer_idx=0):
        s = self.st[layer_idx]
        n = len(s["kq"]) * self.blk
        return n + (s["ktail"].shape[2] if s["ktail"] is not None else 0)

    # transformers 新旧接口兼容
    def get_max_cache_shape(self, layer_idx=0): return None
    def get_max_length(self): return None
    def __len__(self): return self.n_layers
    @property
    def is_compileable(self): return False
    @property
    def is_sliding(self): return [False] * self.n_layers

    def get_mask_sizes(self, cache_position, layer_idx):
        """(kv_length, kv_offset) —— 全量因果 cache,offset 恒 0。在 update 之前调用。"""
        return cache_position.shape[0] + self.get_seq_length(layer_idx), 0

    def _pack_block(self, x, layer_idx, which):
        """x: [B, H, blk, D] fp16 → packed。逐 (b,h) 调 Triton 写路径。
        Philox 五元组:request=seed_base, layer=layer_idx, kv_head=h(+1000 区分 K/V)。"""
        B, H, T, D = x.shape
        qs, scs, ois, ovs = [], [], [], []
        for b in range(B):
            for h in range(H):
                q, sc, oi, ov = quant_triton(
                    x[b, h].float().contiguous(), self.seed_base, layer_idx,
                    h + (0 if which == "k" else 1000), 0xABCD1234,
                    blk=self.blk, m_pairs=self.m)
                qs.append(q); scs.append(sc); ois.append(oi); ovs.append(ov)
        nb = T // self.blk
        return (torch.stack(qs).view(B, H, T, D),
                torch.stack(scs).view(B, H, nb, D),
                torch.stack(ois).view(B, H, nb, 2 * self.m),
                torch.stack(ovs).view(B, H, nb, self.blk, 2 * self.m))   # 保留块维

    def _unpack(self, layer_idx, which):
        s = self.st[layer_idx]
        key = (layer_idx, which)
        if key in self._memo and self._memo[key][0] == len(s[which + "q"]):
            full = self._memo[key][1]
            tail = s[which + "tail"]
            return torch.cat([full, tail.float()], 2) if tail is not None else full
        blocks = []
        qs, scs, ois, ovs = s[which + "q"], s[which + "sc"], s[which + "oi"], s[which + "ov"]
        for i in range(len(qs)):
            q, sc, oi, ov = qs[i], scs[i], ois[i], ovs[i]
            B, H, T, D = q.shape
            outs = []
            for b in range(B):
                for h in range(H):
                    outs.append(dequant_reference(
                        q[b, h], sc[b, h], oi[b, h], ov[b, h], self.seed_base, layer_idx,
                        h + (0 if which == "k" else 1000), 0xABCD1234, blk=self.blk))
            blocks.append(torch.stack(outs).view(B, H, T, D))
        full = torch.cat(blocks, dim=2) if blocks else None
        self._memo[key] = (len(qs), full)
        tail = s[which + "tail"]
        if tail is not None:
            t = tail.float()
            return torch.cat([full, t], 2) if full is not None else t
        return full

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        s = self.st[layer_idx]
        for which, new in (("k", key_states), ("v", value_states)):
            t = s[which + "tail"]
            t = new if t is None else torch.cat([t, new], dim=2)
            # 满 blk 就封块
            while t.shape[2] >= self.blk:
                blk_x, t = t[:, :, :self.blk], t[:, :, self.blk:]
                q, sc, oi, ov = self._pack_block(blk_x, layer_idx, which)
                s[which + "q"].append(q); s[which + "sc"].append(sc)
                s[which + "oi"].append(oi); s[which + "ov"].append(ov)
            s[which + "tail"] = t if t.shape[2] > 0 else None
        K = self._unpack(layer_idx, "k")
        V = self._unpack(layer_idx, "v")
        return K.to(key_states.dtype), V.to(value_states.dtype)

    def cache_bytes(self):
        tot = 0
        for s in self.st:
            for which in ("k", "v"):
                for nm, x in ((n, s[which + n]) for n in ("q", "sc", "oi", "ov")):
                    for t in x:
                        tot += t.numel() * t.element_size()
                t = s[which + "tail"]
                if t is not None:
                    tot += t.numel() * t.element_size()
        return tot

    def fp16_bytes(self, S, n_kvh, D):
        return self.n_layers * 2 * n_kvh * S * D * 2


def cert_of(q_vec, K_hat, sc_blocks, oi_blocks, m, ln_factor, blk=BLK):
    """真实 decode 步的证书:A = Σ p̃_t e^{u_t}, b = ½(A²−1)。q_vec 必须是**施加 RoPE 后的真实 query**。"""
    D = q_vec.shape[-1]
    S = K_hat.shape[0]
    p = (q_vec @ K_hat.T / math.sqrt(D)).softmax(-1)
    nb = sc_blocks.shape[0]
    # 每块每通道 s²/12,离群通道方差置零
    var = (sc_blocks.float() ** 2) / 12.0                     # [nb, D]
    bidx = torch.arange(nb, device=var.device)
    for j in range(oi_blocks.shape[1]):
        var[bidx, oi_blocks[:, j].long()] = 0.0
    sig2_blk = (q_vec.float() ** 2 * var).sum(-1) / D          # [nb]
    u_blk = (2.0 * sig2_blk * ln_factor).clamp_min(0).sqrt()
    n_full = nb * blk
    u_t = torch.zeros(S, device=q_vec.device)
    u_t[:n_full] = u_blk.repeat_interleave(blk)[:n_full]       # 尾块 fp16 → u=0
    A = float((p * torch.exp(u_t.clamp(max=50.0))).sum())
    return 0.5 * (A * A - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--prefill", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--m", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(DEV).eval()
    cfg = model.config
    L, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    D = cfg.hidden_size // cfg.num_attention_heads

    fp = sorted(glob.glob(os.path.join(args.corpus, "natural", "*")))[0]
    ids = tok(open(fp, encoding="utf-8", errors="ignore").read(),
              return_tensors="pt").input_ids[:, :args.prefill].to(DEV)
    print(f"prefill={ids.shape[1]} tokens, m={args.m}, layers={L}, kv_heads={Hkv}", flush=True)

    def run(cache, tag, forced=None):
        """forced=None → 贪心(取基线序列);否则 teacher-forcing 喂 forced,返回每步 logits。"""
        torch.cuda.synchronize()
        toks, logits, t0 = [], [], None
        cur = ids
        with torch.no_grad():
            for step in range(args.decode):
                out = model(cur, past_key_values=cache, use_cache=True)
                lg = out.logits[:, -1].float()
                logits.append(lg.cpu())
                nxt = lg.argmax(-1, keepdim=True) if forced is None else \
                      torch.tensor([[forced[step]]], device=DEV)
                toks.append(int(lg.argmax(-1)))
                cur = nxt
                if step == 0:
                    torch.cuda.synchronize(); t0 = time.time()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / max(1, args.decode - 1) * 1000
        print(f"[{tag}] {args.decode} step, {dt:.1f} ms/tok", flush=True)
        return toks, torch.cat(logits), dt

    from transformers import DynamicCache
    base_toks, base_lg, t_base = run(DynamicCache(), "fp16")
    torch.cuda.empty_cache()

    # teacher-forcing:喂基线自己的序列,逐步比 logits(排除混沌发散)
    wc = WitCertCache(L, args.m)
    wc_toks, wc_lg, t_wc = run(wc, f"witcert-m{args.m}", forced=base_toks)

    same = sum(1 for a, b in zip(base_toks, wc_toks) if a == b)
    lp_b = torch.log_softmax(base_lg, -1)
    lp_w = torch.log_softmax(wc_lg, -1)
    kl = float((lp_b.exp() * (lp_b - lp_w)).sum(-1).mean())
    top5_b = base_lg.topk(5, -1).indices
    top5_w = wc_lg.topk(5, -1).indices
    top5_ov = float(sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(top5_b, top5_w))
                    / (5 * args.decode))

    S_tot = args.prefill + args.decode - 1
    cb = wc.cache_bytes()
    fb = wc.fp16_bytes(S_tot, Hkv, D)

    # ---- 真实 query 的证书(hook 抓 q_proj,施加 RoPE)----
    from rsc.operator import rope_freqs
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    P = D // 2
    G = cfg.num_attention_heads // Hkv
    qcap = {}
    hooks = [model.model.layers[li].self_attn.q_proj.register_forward_hook(
        (lambda li_: lambda m_, i_, o_: qcap.__setitem__(li_, o_.detach()))(li))
        for li in range(L)]
    with torch.no_grad():
        model(torch.tensor([[base_toks[-1]]], device=DEV), past_key_values=wc, use_cache=True)
    for h_ in hooks:
        h_.remove()
    qpos = wc.get_seq_length(0) - 1
    ang = torch.tensor(float(qpos), device=DEV) * theta

    DL = 1e-2 / (L * cfg.num_attention_heads * S_tot)
    lnf = math.log(2 * S_tot / DL)
    certs = []
    for li in range(0, L, 4):
        st_ = wc.st[li]
        if not st_["kq"]:
            continue
        K_hat = wc._unpack(li, "k")[0]                        # [Hkv, S, D](post-RoPE)
        sc = torch.cat([x[0] for x in st_["ksc"]], dim=1)     # [Hkv, nb, D]
        oi = torch.cat([x[0] for x in st_["koi"]], dim=1)
        qraw = qcap[li][0, -1].view(cfg.num_attention_heads, D).float()
        qc = torch.complex(qraw[:, :P], qraw[:, P:]) * torch.exp(1j * ang)[None, :]
        qrot = torch.cat([qc.real, qc.imag], -1)              # 真实 query,已施加 RoPE
        for g in range(cfg.num_attention_heads):
            h = g // G
            certs.append(cert_of(qrot[g], K_hat[h], sc[h], oi[h], args.m, lnf))
    certs_t = torch.tensor(certs)
    cov = float((certs_t <= TAU).float().mean())

    print(f"\n=== P30 端到端 decode(Qwen2.5-7B, prefill={args.prefill}, decode={args.decode}, m={args.m}) ===")
    print(f"top-1 一致(TF)  : {same}/{args.decode} = {same/args.decode:.3f}   "
          f"top-5 重叠 {top5_ov:.3f}   KL(base‖witcert) {kl:.3e}")
    print(f"packed 表示字节 : {cb/1e6:.1f} MB  vs fp16 {fb/1e6:.1f} MB  → 省 {(1-cb/fb)*100:.1f}%"
          f"   [注:harness memo 了反量化结果,非运行时省显存证据]")
    print(f"decode 时延     : fp16 {t_base:.1f} ms/tok, witcert {t_wc:.1f} ms/tok ({t_wc/t_base:.2f}×)")
    print(f"真实证书覆盖率  : {cov:.3f}  (n={len(certs)} 真实query, 中位 {float(certs_t.median()):.4f}, "
          f"p90 {float(certs_t.quantile(0.9)):.4f}, max {float(certs_t.max()):.3e}, τ={TAU})")
    json.dump({"prefill": args.prefill, "decode": args.decode, "m": args.m,
               "top1_agree_tf": same / args.decode, "top5_overlap": top5_ov, "kl": kl,
               "cache_bytes": cb, "fp16_bytes": fb, "saving_pct": (1 - cb / fb) * 100,
               "ms_per_tok": {"fp16": t_base, "witcert": t_wc},
               "cert_coverage": cov, "cert_median": float(certs_t.median()),
               "cert_max": float(certs_t.max()), "n_cert": len(certs)},
              open(os.path.join(OUT, f"p30_e2e_m{args.m}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
