import torch

torch.manual_seed(0)

OUT_DIM = 256
IN_DIM = 512
N_CALIB = 64
GROUP = 128
BITS = 4
QMAX = 2 ** (BITS - 1) - 1


def make_data():
    w = torch.randn(OUT_DIM, IN_DIM) * 0.02
    x = torch.randn(N_CALIB, IN_DIM) * 0.5
    salient = torch.tensor([3, 17, 45, 88, 130, 201, 333, 400, 455, 500])
    x[:, salient] *= 12.0
    return w, x


def quant_group(w, group=GROUP):
    rows, cols = w.shape
    pad = (-cols) % group
    if pad:
        w = torch.cat([w, torch.zeros(rows, pad)], dim=1)
    wg = w.reshape(rows, -1, group)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    scale = amax / QMAX
    q = (wg / scale).round().clamp(-QMAX - 1, QMAX)
    wq = (q * scale).reshape(rows, -1)
    return wq[:, :cols]


def awq_scale(x, alpha):
    return x.abs().mean(dim=0).pow(alpha).clamp(min=1e-5)


def quant_rtn(w, x):
    return quant_group(w)


# AWQ
def quant_awq(w, x, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    best = None
    for a in alphas:
        s = awq_scale(x, a)
        wq = quant_group(w * s.view(1, -1)) / s.view(1, -1)
        err = rel_err(wq, w, x)
        if best is None or err < best[0]:
            best = (err, a, wq)
    return best[2], best[1]

# GPTQ
def quant_gptq(w, x, damp=0.01, blocksize=GROUP):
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


def rel_err(wq, w, x):
    return (wq @ x.t() - w @ x.t()).norm() / (w @ x.t()).norm()


def main():
    w, x = make_data()
    ref = w @ x.t()

    rtn = quant_rtn(w, x)
    awq, alpha = quant_awq(w, x)
    gptq = quant_gptq(w, x)

    print(f"shape: W{w.shape}  X{x.shape}  group={GROUP}  bits={BITS}")
    print()
    print("AWQ alpha sweep:")
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = awq_scale(x, a)
        wq = quant_group(w * s.view(1, -1)) / s.view(1, -1)
        print(f"  alpha={a:<6.2f} rel_err={rel_err(wq, w, x):>8.4%}")
    print()
    print(f"{'scheme':<12}{'rel_err vs fp32':>18}")
    print(f"{'RTN':<12}{rel_err(rtn, w, x):>18.4%}")
    print(f"{'AWQ(a=%.2f)' % alpha:<12}{rel_err(awq, w, x):>18.4%}")
    print(f"{'GPTQ':<12}{rel_err(gptq, w, x):>18.4%}")

    print()
    print("sparsity check (zero-ratio of quantized values):")
    for name, wq in (("RTN", rtn), ("AWQ", awq), ("GPTQ", gptq)):
        print(f"  {name:<6} {(wq == 0).float().mean():.2%}")


if __name__ == "__main__":
    main()