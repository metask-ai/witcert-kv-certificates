"""P11 聚合概率证书:对注意力加权聚合量直接做集中,无逐token union bound。
抖动量化下 eps_t 独立零均值,std_t = sqrt(sum_b ||q_b||^2 rho_tb^2 / P_b)/sqrt(D)。
TV界 = 0.5*(0.798*sum_t p~_t std_t + 2*ka*sqrt(sum_t p~_t^2 std_t^2)) * e^{2*c3max}
  c3max = 3*max_t std_t(仅用于指数倾斜修正), ka=3(聚合slack)。
python p11_agg_cert.py --model <path> --seqlen 8192 --dtype bfloat16
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
from p0_premises import load_corpus, capture_qk
from p5_cert_quant import head_logits
from p10_prob_cert import quantize_v

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4, 3, 2]
TAUS = [0.05, 0.1, 0.2]
BANDS = 8
KA = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--skip-ppl", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dt = torch.float32 if args.dtype == "float32" else torch.bfloat16
    gen = torch.Generator().manual_seed(0)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    Pb = P // BANDS
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)
    _, valid_ids = load_corpus(args.seqlen, tok)
    qk_v = capture_qk(model, valid_ids)

    rows = []
    for li in range(len(qk_v)):
        q_r, k_r = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            k_head = k_r[:, hk, :]
            qc = complexify(q_r[:, hk * G, :], D)
            kc = complexify(k_head, D)
            ex, mask = head_logits(kc, qc, theta, D)
            p = ex.masked_fill(~mask, -1e30).softmax(-1)
            qcp = qc[-128:]
            for bits in BITS:
                kq = quantize_v(k_head, bits, dither=True, gen=gen)
                rc = kc - complexify(kq, D)
                aq, _ = head_logits(complexify(kq, D), qc, theta, D)
                pq = aq.masked_fill(~mask, -1e30).softmax(-1)
                eps = (aq - ex).masked_fill(~mask, 0.0)
                tv_true = float((0.5 * (p - pq).abs().sum(-1)).mean())
                qb2 = qcp.abs().pow(2).view(128, BANDS, Pb).sum(-1)
                rb2 = rc.abs().pow(2).view(-1, BANDS, Pb).sum(-1)
                var = (qb2 @ (rb2 / Pb).T) / D                       # [N,S] std_t^2
                std = var.sqrt().masked_fill(~mask, 0.0)
                mean_term = 0.798 * (pq * std).sum(-1)
                slack = 2 * KA * (pq.pow(2) * var).sum(-1).sqrt()
                c3max = (3 * std).amax(-1).clamp(max=4)
                wb_t = 0.5 * (mean_term + slack) * torch.exp(2 * c3max)
                wb = float(wb_t.mean())
                rows.append({"layer": li, "kv_head": hk, "bits": bits,
                             "tv_true": tv_true, "witness": wb})
        if li % 7 == 0:
            print(f"layer {li}/{len(qk_v)} done", flush=True)

    import statistics as st
    heads = sorted({(r["layer"], r["kv_head"]) for r in rows})
    print(f"\nmodel={os.path.basename(args.model)} seqlen={args.seqlen} 聚合概率证书(dither)")
    print("tau  | 平均bits | TV违约")
    summary = {}
    choice = {}
    for tau in TAUS:
        bc = {}
        for h in heads:
            ok = [r["bits"] for r in rows if (r["layer"], r["kv_head"]) == h and r["witness"] <= tau]
            bc[h] = min(ok, default=16)
        sel = [r for r in rows if r["witness"] <= tau]
        viol = sum(1 for r in sel if r["tv_true"] > r["witness"] + 1e-3)
        print(f"{tau:4.2f} | {st.mean(bc.values()):7.2f} | {viol}/{len(sel)}")
        summary[str(tau)] = {"bits": st.mean(bc.values()), "viol": f"{viol}/{len(sel)}"}
        choice[tau] = bc

    result = {"summary": summary}
    if not args.skip_ppl:
        bits_w = choice[0.05]

        def install(choice_map):
            hooks = []
            gen2 = torch.Generator().manual_seed(1)
            for li, layer in enumerate(model.model.layers):
                bs = [choice_map.get((li, hk), 16) for hk in range(cfg.num_key_value_heads)]
                def mk(bs_):
                    def hook(mod, inp, out):
                        o = out.view(out.shape[0], out.shape[1], cfg.num_key_value_heads, D)
                        parts = []
                        for hh, b in enumerate(bs_):
                            x = o[:, :, hh, :]
                            if b >= 16:
                                parts.append(x)
                            else:
                                xf = x.reshape(-1, D).float()
                                parts.append(quantize_v(xf, b, True, gen2).to(x.dtype).view_as(x))
                        return torch.stack(parts, 2).view_as(out)
                    return hook
                hooks.append(layer.self_attn.k_proj.register_forward_hook(mk(bs)))
            return lambda: [h.remove() for h in hooks]

        def ppl_chunked(ids, chunk=1024):
            with torch.no_grad():
                logits = model(ids.to(DEV)).logits[0]
                total, n = 0.0, 0
                for i in range(0, ids.shape[1] - 1, chunk):
                    sl = logits[i : i + chunk].float()
                    tgt = ids[0, i + 1 : i + 1 + sl.shape[0]].to(DEV)
                    total += torch.nn.functional.cross_entropy(
                        sl[: tgt.shape[0]], tgt, reduction="sum").item()
                    n += tgt.shape[0]
                del logits
                torch.cuda.empty_cache() if DEV == "cuda" else None
                return math.exp(total / n)

        torch.cuda.empty_cache() if DEV == "cuda" else None
        base = ppl_chunked(valid_ids)
        rm = install(bits_w)
        pw = ppl_chunked(valid_ids)
        rm()
        print(f"PPL @tau=0.05: baseline={base:.3f} -> {pw:.3f}  平均bits={st.mean(bits_w.values()):.2f}")
        result["ppl"] = {"base": base, "witness": pw, "avg_bits": st.mean(bits_w.values())}

    fn = os.path.join(OUT, f"p11_{os.path.basename(args.model)}_{args.seqlen}.json")
    json.dump(result, open(fn, "w"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
