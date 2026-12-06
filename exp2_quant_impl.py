import torch
from exp1_rtn_awq_gptq import make_data, rel_err, quant_group, awq_scale, QMAX, GROUP


def awq_quantize(w, x, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    best = None
    for a in alphas:
        s = awq_scale(x, a)
        wq = quant_group(w * s.view(1, -1)) / s.view(1, -1)
        err = rel_err(wq, w, x)
        if best is None or err < best[0]:
            best = (err, a, wq)
    return best[2], best[1]


def gptq_quantize(w, x, damp=0.01, blocksize=GROUP):
    h = 2.0 * x.t() @ x
    h += torch.eye(h.shape[0]) * damp * torch.diag(h).mean()
    h_inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    wq = torch.zeros_like(w)
    for r in range(w.shape[0]):
        w_row = w[r].clone()
        for g0 in range(0, w.shape[1], blocksize):
            g1 = min(g0 + blocksize, w.shape[1])
            amax = w_row[g0:g1].abs().max().clamp(min=1e-8)
            scale = amax / QMAX
            for k in range(g0, g1):
                q = (w_row[k] / scale).round().clamp(-QMAX - 1, QMAX)
                wq[r, k] = q * scale
                err = (w_row[k] - wq[r, k]) / h_inv[k, k]
                if k + 1 < g1:
                    w_row[k + 1:g1] -= err * h_inv[k, k + 1:g1]
    return wq


def main():
    w, x = make_data()

    awq, alpha = awq_quantize(w, x)
    gptq = gptq_quantize(w, x)
    rtn = quant_group(w)

    print(f"{'scheme':<14}{'rel_err':>10}")
    print(f"{'RTN':<14}{rel_err(rtn, w, x):>10.4%}")
    print(f"{'AWQ(a=%.2f)' % alpha:<14}{rel_err(awq, w, x):>10.4%}")
    print(f"{'GPTQ':<14}{rel_err(gptq, w, x):>10.4%}")

    assert rel_err(awq, w, x) <= 0.09, "AWQ 未达标（应 <= 9%）"
    assert rel_err(gptq, w, x) <= 0.105, "GPTQ 未达标（应 <= 10.5%）"
    print("pass")


if __name__ == "__main__":
    main()