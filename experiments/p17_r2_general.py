"""P17(R2):跨模型/跨域泛化 + delta风险-覆盖率曲线(论文主图数据)。
六审规格:在线block scale(块内自定标,block=256,无全序列amax)、块内离群对(写时per-block选择,
全在线无校准依赖)、delta∈{1e-4,1e-3,1e-2,5e-2}、tanh(uniform Delta=max_t)为delta=0参考、
联合K+V逐事件、KV-head any-of-G、q位置64个均匀分散。
python p17_r2_general.py --model <path> --domains natural code needle --docs 20 --seqlen 8192
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
DELTAS = [1e-4, 1e-3, 1e-2, 5e-2]
TAU_K = 0.2
TAU_V = 0.05
M_PAIRS = 4
BITS = 8
BLK = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--domains", nargs="*", default=["natural", "code", "needle"])
    ap.add_argument("--docs", type=int, default=20)
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if os.environ.get("WC_DEVMAP") == "auto":       # 70B 级:分层铺多卡(hook 逻辑不变)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="auto").eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    Hkv = cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    S = args.seqlen
    NQ = 64
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
    mask = pos[None, :] <= pos[qpos][:, None]
    NB = S // BLK
    qmax = 2 ** (BITS - 1) - 1

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    def capture(ids):
        caps = []
        hooks = []
        def mk(lc, name):
            def h(m, i, o): lc[name] = o.detach().to(DEV)   # devmap 多卡时统一搬回 cuda:0
            return h
        for layer in model.model.layers:
            lc = {}; caps.append(lc)
            for nm in ("q", "k", "v"):
                hooks.append(getattr(layer.self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model(ids.to(DEV))
        for h in hooks: h.remove()
        return caps

    gen = torch.Generator().manual_seed(0)
    results = []
    for dom in args.domains:
        files = sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[: args.docs]
        for fi, fp in enumerate(files):
            text = open(fp, encoding="utf-8", errors="ignore").read()
            ids = tok(text, return_tensors="pt").input_ids[:, :S]
            if ids.shape[1] < S:
                continue
            caps = capture(ids)
            agg = {str(d): {"jq": 0, "jkv": 0, "n": 0, "nkv": 0, "viol": 0} for d in DELTAS}
            agg["tanh"] = {"jq": 0, "jkv": 0, "n": 0, "nkv": 0, "viol": 0}
            for li in range(L):
                lc = caps[li]
                q_all = lc["q"][0].view(S, cfg.num_attention_heads, D)
                k_all = lc["k"][0].view(S, Hkv, D)
                v_all = lc["v"][0].view(S, Hkv, D)
                for hk in range(Hkv):
                    Krot = rot(k_all[:, hk, :])
                    Vv = v_all[:, hk, :].float()
                    # 在线block量化(K):块内自定标+块内离群对fp16
                    Kb = Krot.view(NB, BLK, D)
                    sk = Kb.abs().amax(1) / (qmax - 0.5)              # [NB,D]
                    u = (torch.rand(Kb.shape, generator=gen) - 0.5).to(DEV)
                    Khat = ((Kb / sk[:, None, :].clamp_min(1e-8) + u).round() - u) * sk[:, None, :]
                    psc = sk[:, :P] ** 2 + sk[:, P:] ** 2              # [NB,P]
                    op = psc.topk(M_PAIRS, dim=-1).indices             # [NB,M]
                    oc = torch.cat([op, op + P], -1)                   # [NB,2M]
                    bidx = torch.arange(NB, device=DEV)
                    for m in range(2 * M_PAIRS):
                        Khat[bidx, :, oc[:, m]] = Kb[bidx, :, oc[:, m]]
                    vark = (sk ** 2 / 12.0)                            # [NB,D]
                    vark.scatter_(1, oc, 0.0)
                    Khat = Khat.view(S, D)
                    vark_t = vark[:, None, :].expand(NB, BLK, D).reshape(S, D)
                    skmax_t = sk[:, None, :].expand(NB, BLK, D).reshape(S, D)
                    # V在线block量化
                    Vb = Vv.view(NB, BLK, D)
                    sv = Vb.abs().amax(1) / (qmax - 0.5)
                    uv = (torch.rand(Vb.shape, generator=gen) - 0.5).to(DEV)
                    Vhat = (((Vb / sv[:, None, :].clamp_min(1e-8) + uv).round() - uv) * sv[:, None, :]).view(S, D)
                    rhov = (Vv - Vhat).norm(dim=-1)
                    Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                    ex = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                    aq = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                    p_ex = ex.masked_fill(~mask[None], -1e30).softmax(-1)
                    pq = aq.masked_fill(~mask[None], -1e30).softmax(-1)
                    tvK = 0.5 * (p_ex - pq).abs().sum(-1)
                    # value侧(确定性)
                    bV = (pq * rhov[None, None, :]).sum(-1)
                    ynorm = (pq * Vv.norm(dim=-1)[None, None, :]).sum(-1).clamp_min(1e-8)
                    passV = (bV / ynorm) <= TAU_V
                    yv = torch.einsum("gns,sd->gnd", pq, Vv)
                    yvh = torch.einsum("gns,sd->gnd", pq, Vhat)
                    violV = int(((yv - yvh).norm(dim=-1) / ynorm > bV / ynorm + 1e-6).sum())
                    # K侧per-token方差(逐token block scale)
                    Vt = torch.einsum("gnd,sd->gns", Qg ** 2, vark_t) / D          # [G,NQ,S]
                    # tanh参考:uniform Delta=max_t Σ|q_c|s_c/2/√d
                    Dt = torch.einsum("gnd,sd->gns", Qg.abs(), skmax_t / 2) / math.sqrt(D)
                    b_tanh = torch.tanh(Dt.masked_fill(~mask[None], 0).amax(-1))
                    for dl in DELTAS:
                        dloc = dl / (L * cfg.num_attention_heads * S)
                        lnf = math.log(2 * S / dloc)
                        ut = (2 * Vt * lnf).sqrt().masked_fill(~mask[None], 0)
                        logEc = torch.logsumexp(pq.clamp_min(1e-30).log() + ut, dim=-1).clamp_min(0)
                        bK = torch.where(logEc < 0.34, 0.5 * torch.expm1(2 * logEc), torch.ones_like(logEc)).clamp(max=1)
                        joint = (bK <= TAU_K) & passV
                        a = agg[str(dl)]
                        a["jq"] += int(joint.sum()); a["n"] += joint.numel()
                        a["jkv"] += int(joint.all(0).sum()); a["nkv"] += joint.shape[1]
                        a["viol"] += int((tvK > bK + 1e-6).sum()) + violV
                    joint_t = (b_tanh <= TAU_K) & passV                # b_tanh:[G,NQ]
                    at = agg["tanh"]
                    at["jq"] += int(joint_t.sum()); at["n"] += joint_t.numel()
                    at["jkv"] += int(joint_t.all(0).sum()); at["nkv"] += joint_t.shape[1]
                    at["viol"] += int((tvK > b_tanh + 1e-6).sum())      # tvK与b_tanh同为[G,NQ]
            rec = {"model": os.path.basename(args.model), "domain": dom, "doc": os.path.basename(fp)}
            for k, a in agg.items():
                rec[f"jq_{k}"] = a["jq"] / max(a["n"], 1)
                rec[f"jkv_{k}"] = a["jkv"] / max(a["nkv"], 1)
                rec[f"viol_{k}"] = a["viol"]
            results.append(rec)
            print(f"{dom}/{os.path.basename(fp)}: jkv@1e-2={rec['jkv_0.01']:.3f} tanh={rec['jkv_tanh']:.3f}", flush=True)
    import statistics as st
    print("\n=== 按域汇总(KV-head联合步通过率) ===")
    print("domain | " + " | ".join(f"δ={d}" for d in DELTAS) + " | tanh(δ=0)")
    for dom in args.domains:
        rs = [r for r in results if r["domain"] == dom]
        if not rs:
            continue
        line = [st.mean(r[f"jkv_{d}"] for r in rs) for d in map(str, DELTAS)] + [st.mean(r["jkv_tanh"] for r in rs)]
        print(f"{dom:8s} | " + " | ".join(f"{x:.3f}" for x in line))
    tv = sum(r[f"viol_{d}"] for r in results for d in map(str, DELTAS))
    print(f"subG违约合计(全delta): {tv};tanh违约: {sum(r['viol_tanh'] for r in results)}")
    fn = os.path.join(OUT, f"p17_{os.path.basename(args.model)}_{S}{args.tag}.json")
    json.dump(results, open(fn, "w"))
    print("saved", fn)


if __name__ == "__main__":
    main()
