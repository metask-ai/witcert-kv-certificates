"""P28:长 CoT 工况的证书行为(R1-Distill-Qwen-7B)。

推理模型的注意力分布与普通长文不同(长自回归轨迹、大量自注意到已生成 token),
这是证书从未验证过的工况类别。本实验回答三问:
  Q1 证书覆盖率在长 CoT 的 KV 上是否塌陷?
  Q2 生成轨迹变长时(2k→16k)覆盖率如何演化?
  Q3 与非推理模型(Qwen2.5-7B)在同长度下相比如何?

方法:让 R1 模型在 MATH 类问题上真实生成长轨迹,抓取其 KV,在真实 KV 上算证书。
python p28_longcot.py [--max-new 4096] [--n 4]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
M_PAIRS = 4
TAU = 0.2
DELTA_REQ = 1e-2

PROMPTS = [
    "Let $f(x) = x^3 - 3x + 1$. Find all real roots of $f(f(x)) = 0$, and justify each step.",
    "A positive integer $n$ has exactly 12 divisors. What is the smallest such $n$? Reason carefully.",
    "Prove that for any positive reals $a,b,c$ with $abc=1$, we have $a+b+c \\ge 3$. Then find when equality holds.",
    "In how many ways can 8 distinct books be split into 3 nonempty groups? Show the reasoning.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/R1-Distill-Qwen-7B"))
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    Hkv = cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    SAMPLE_LAYERS = list(range(0, L, 6))
    print(f"模型 {os.path.basename(args.model)}: L={L} Hkv={Hkv} D={D} G={G}")

    results = []
    for i, prompt in enumerate(PROMPTS[:args.n]):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.to(DEV)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new, do_sample=True,
                                 temperature=0.6, top_p=0.95, pad_token_id=tok.eos_token_id)
        full = out[0]
        S_raw = full.shape[0]
        S = (S_raw // BLK) * BLK        # 尾块按活动块策略保持 fp16,不计入
        if S < BLK * 4:
            print(f"  轨迹过短({S_raw}),跳过")
            continue
        print(f"  样本{i}: 生成 {S_raw - ids.shape[1]} token,总长 {S_raw}(取 {S} 用于证书)", flush=True)

        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, inp, o): lc[nm] = o.detach()
            return h
        for li_ in SAMPLE_LAYERS:
            lc = {}; caps[li_] = lc
            for nm in ("q", "k"):
                hooks.append(getattr(model.model.layers[li_].self_attn, nm + "_proj")
                             .register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(full[:S].unsqueeze(0))
        for h in hooks: h.remove()

        pos = torch.arange(S, dtype=torch.float32, device=DEV)
        NQ = 64
        qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
        mask = pos[None, :] <= pos[qpos][:, None]
        dloc = DELTA_REQ / (L * cfg.num_attention_heads * S)
        lnf = math.log(2 * S / dloc)
        nb = S // BLK

        def rot(x):
            xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
            return torch.cat([xc.real, xc.imag], -1)

        cov_q, cov_kv, ent = [], [], []
        for li in SAMPLE_LAYERS:
            q_all = caps[li]["q"][0].view(S, cfg.num_attention_heads, D)
            k_all = caps[li]["k"][0].view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :]).contiguous()
                Kb = Krot.view(nb, BLK, D)
                sc = (Kb.abs().amax(1) / 126.5).clamp_min(1e-8).half().float()
                psc = sc[:, :P] ** 2 + sc[:, P:] ** 2
                op = psc.topk(M_PAIRS, dim=-1).indices
                oc = torch.cat([op, op + P], -1)
                var = sc ** 2 / 12.0
                var.scatter_(1, oc, 0.0)
                u = (torch.rand(Kb.shape, device=DEV) - 0.5)
                Khat = (((Kb / sc[:, None, :] + u).round() - u) * sc[:, None, :])
                bidx = torch.arange(nb, device=DEV)
                for m in range(oc.shape[1]):
                    Khat[bidx, :, oc[:, m]] = Kb[bidx, :, oc[:, m]]
                Khat = Khat.view(S, D)
                Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                pq = (torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                      ).masked_fill(~mask[None], -1e30).softmax(-1)
                ent.append(float((-pq.clamp_min(1e-12).log() * pq).sum(-1).mean()))
                sig2_b = torch.einsum("gnd,bd->gnb", Qg ** 2, var) / D          # [G,NQ,nb]
                u_b = (2 * sig2_b * lnf).sqrt()
                mass_b = pq.view(G, NQ, nb, BLK).sum(-1)
                A = (mass_b * u_b.clamp(max=50).exp()).sum(-1)
                cert = (0.5 * (A * A - 1)).clamp(0, 1)
                passm = cert <= TAU
                cov_q.append(float(passm.float().mean()))
                cov_kv.append(float(passm.all(0).float().mean()))
                del Krot, Kb, Khat, Qg, pq, sig2_b, u_b, mass_b, A, cert, passm
                torch.cuda.empty_cache()
            del q_all, k_all
        del caps
        torch.cuda.empty_cache()
        import statistics as st
        r = {"sample": i, "S": S, "gen_tokens": S_raw - ids.shape[1],
             "cov_query_head": st.mean(cov_q), "cov_kv_head": st.mean(cov_kv),
             "attn_entropy": st.mean(ent)}
        results.append(r)
        print(f"    query头覆盖率 {r['cov_query_head']:.3f}  KV头覆盖率 {r['cov_kv_head']:.3f}  "
              f"注意力熵 {r['attn_entropy']:.2f}", flush=True)

    import statistics as st
    if results:
        print(f"\n=== 长 CoT 证书行为(R1-Distill-7B, τ={TAU}, δ_req={DELTA_REQ}) ===")
        print(f"样本数 {len(results)},平均生成 {st.mean(r['gen_tokens'] for r in results):.0f} token")
        print(f"query头覆盖率 {st.mean(r['cov_query_head'] for r in results):.3f}")
        print(f"KV头覆盖率(any-of-G) {st.mean(r['cov_kv_head'] for r in results):.3f}")
        print(f"注意力熵 {st.mean(r['attn_entropy'] for r in results):.2f}"
              f"(对照:非推理长文通常 4-6)")
    json.dump(results, open(os.path.join(OUT, "p28_longcot.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
