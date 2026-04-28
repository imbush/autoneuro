import torch
import torch.nn as nn


def _linear_weights(layers):
    return [layers[i].weight for i in range(len(layers)) if isinstance(layers[i], nn.Linear)]


def hoyer(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        wf = w.flatten()
        l1 = wf.abs().sum()
        l2 = torch.sqrt((wf ** 2).sum() + 1e-12)
        res = res + l1 / l2
    return res


def norm_entropy(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        a = w.abs().flatten() + 1e-12
        p = a / a.sum()
        res = res + -(p * torch.log(p)).sum()
    return res


def nuclear(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        s = torch.linalg.svdvals(w)
        res = res + s.sum()
    return res


def l_half(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        res = res + (w.abs() + 1e-8).pow(0.5).sum()
    return res


def inv_kurt(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        wf = w.flatten()
        c = wf - wf.mean()
        var = (c ** 2).mean() + 1e-12
        kurt = (c ** 4).mean() / (var ** 2)
        res = res + 1.0 / (1.0 + kurt)
    return res


def cos_repulse(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        n = w / (w.norm(dim=1, keepdim=True) + 1e-8)
        g = n @ n.T
        eye = torch.eye(g.size(0), device=g.device, dtype=g.dtype)
        res = res + ((g - eye) ** 2).sum()
    return res


def jac_frob(layers, acts):
    weights = _linear_weights(layers)
    J = weights[0].T  # (in, hidden)
    for w in weights[1:]:
        J = J @ w.T  # propagate through (in, ..., out)
    return (J ** 2).sum()


def act_decorr(layers, acts):
    res = 0.0
    for a in acts:
        n = a - a.mean(dim=0, keepdim=True)
        n = n / (n.norm(dim=0, keepdim=True) + 1e-8)
        g = n.T @ n
        eye = torch.eye(g.size(0), device=g.device, dtype=g.dtype)
        res = res + ((g - eye) ** 2).sum()
    return res


def eig_entropy(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        s = torch.linalg.svdvals(w) ** 2 + 1e-12
        p = s / s.sum()
        res = res + -(p * torch.log(p)).sum()
    return res


def ternary(layers, acts):
    res = 0.0
    for w in _linear_weights(layers):
        d = torch.minimum(torch.minimum(w ** 2, (w - 1) ** 2), (w + 1) ** 2)
        res = res + d.sum()
    return res


# =============================================================================
# Refined v2 — fixes for the underperformers in the v1 run.
# =============================================================================


def hoyer_bounded(layers, acts):
    """Penalty = sum_l (1 - normalized_hoyer(W_l)) ∈ [0,1] per layer.

    normalized_hoyer = (sqrt(n) - ||w||_1/||w||_2) / (sqrt(n) - 1) — scale-invariant
    AND bounded, so SGD can't blow weights up to satisfy it.
    """
    res = 0.0
    for w in _linear_weights(layers):
        wf = w.flatten()
        n = float(wf.numel())
        l1 = wf.abs().sum()
        l2 = torch.sqrt((wf ** 2).sum() + 1e-12)
        sn = n ** 0.5
        h = (sn - l1 / l2) / (sn - 1.0 + 1e-12)
        res = res + (1.0 - h)
    return res


def norm_entropy_anchored(layers, acts):
    """Entropy of |w|/sum|w|, multiplied by ||w||_F so weights can't inflate freely."""
    res = 0.0
    for w in _linear_weights(layers):
        a = w.abs().flatten() + 1e-12
        p = a / a.sum()
        H = -(p * torch.log(p)).sum()
        fro = torch.sqrt((w ** 2).sum() + 1e-12)
        res = res + H * fro
    return res


def jac_frob_norm(layers, acts):
    """Weight-product Jacobian Frobenius², normalized by numel — dimension-stable."""
    weights = _linear_weights(layers)
    if not weights:
        return torch.tensor(0.0)
    J = weights[0]
    for w in weights[1:]:
        J = w @ J
    return (J ** 2).sum() / float(J.numel())


def act_decorr_cov(layers, acts):
    """Off-diagonal of normalized activation covariance (proper feature-decorrelation)."""
    res = 0.0
    for a in acts:
        N = a.shape[0]
        c = a - a.mean(dim=0, keepdim=True)
        std = c.std(dim=0, unbiased=False, keepdim=True) + 1e-8
        z = c / std
        cov = (z.T @ z) / float(N)
        eye = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
        res = res + ((cov - eye) ** 2).sum() - ((cov.diag() - 1.0) ** 2).sum()
    return res


def eff_rank_target(layers, acts, target=4):
    """Pull effective rank (Σσ)²/Σσ² toward target value (default k=4)."""
    res = 0.0
    for w in _linear_weights(layers):
        s = torch.linalg.svdvals(w) + 1e-12
        eff = (s.sum() ** 2) / (s ** 2).sum()
        res = res + (eff - float(target)) ** 2
    return res


# =============================================================================
# New v2 — entirely new exotic regularisers.
# =============================================================================


def block_stripe(layers, acts, k=4):
    """Partition each layer's in/out dims into k contiguous blocks; penalize the
    weight mass that lies OUTSIDE the block-diagonal alignment.

    Direct modularity inducer: a layer that satisfies this is literally a block-
    diagonal map between k input groups and k output groups.
    """
    res = 0.0
    for w in _linear_weights(layers):
        out_dim, in_dim = w.shape  # PyTorch convention: (out, in)
        ob = out_dim // k
        ib = in_dim // k
        if ob == 0 or ib == 0:
            continue
        mask = torch.ones_like(w)
        for b in range(k):
            o0, o1 = b * ob, (b + 1) * ob if b < k - 1 else out_dim
            i0, i1 = b * ib, (b + 1) * ib if b < k - 1 else in_dim
            mask[o0:o1, i0:i1] = 0.0
        res = res + (w * mask).pow(2).sum()
    return res


def spectral_gap(layers, acts, k=4):
    """Maximize the eigengap at position k of the symmetric normalized Laplacian
    on the columns-similarity graph. Penalty = sum_l 1/(1+gap_l), bounded in (0,1].

    This turns the modularity metric we report into the training objective.
    """
    res = 0.0
    for w in _linear_weights(layers):
        # similarity between output columns of |W| (cf. utils.graphs.getS)
        x = w.abs().T + 1e-7  # (in, out)
        col_norms = (x ** 2).sum(dim=0).sqrt() + 1e-12
        S = (x.T @ x) / (col_norms.unsqueeze(0) * col_norms.unsqueeze(1))
        d = (S.sum(dim=1) + 1e-12).sqrt()
        L_sym = torch.eye(S.size(0), device=S.device, dtype=S.dtype) \
                - (S / d.unsqueeze(1)) / d.unsqueeze(0)
        eigvals = torch.linalg.eigvalsh(L_sym)
        if eigvals.numel() > k:
            gap = eigvals[k] - eigvals[k - 1]
            res = res + 1.0 / (1.0 + gap)
    return res


def path_l1(layers, acts):
    """Sum over all input-output paths of the product of |weights| along the path:
    = 1^T (|W_L| @ ... @ |W_1|) 1. Penalizes total absolute signal flow.
    """
    weights = _linear_weights(layers)
    if not weights:
        return torch.tensor(0.0)
    M = weights[0].abs()
    for w in weights[1:]:
        M = w.abs() @ M
    return M.sum()


def row_dispersion(layers, acts):
    """1/(1+var(row L2 norms)). Minimizing this maximizes the spread of per-neuron
    norms — pushes some neurons large, some small (specialization)."""
    res = 0.0
    for w in _linear_weights(layers):
        norms = w.norm(dim=1)
        v = norms.var(unbiased=False)
        res = res + 1.0 / (1.0 + v)
    return res


def commutator(layers, acts):
    """||W_{i+1}^T W_{i+1} - W_i W_i^T||_F^2 across adjacent layers — pushes them
    to share singular structure (a soft commutativity constraint)."""
    weights = _linear_weights(layers)
    res = 0.0
    for i in range(len(weights) - 1):
        wi = weights[i]
        wj = weights[i + 1]
        a = wj.T @ wj          # (in_{i+1}, in_{i+1}) = (out_i, out_i)
        b = wi @ wi.T          # (out_i, out_i)
        if a.shape == b.shape:
            res = res + ((a - b) ** 2).sum()
    return res


# =============================================================================
# v3 — new indirect / capacity-style regularisers, inspired by the v2 winners
# (PathL1, CosRepulse, JacFrobNorm). All avoid directly imposing a partition
# structure on the weights.
# =============================================================================


def _path_matrix(layers):
    weights = _linear_weights(layers)
    if not weights:
        return None
    M = weights[0].abs()
    for w in weights[1:]:
        M = w.abs() @ M
    return M


def path_l2(layers, acts):
    """Sum of squared input-output path-products. A quadratic version of PathL1
    that puts disproportionate pressure on the heaviest paths."""
    M = _path_matrix(layers)
    if M is None:
        return torch.tensor(0.0)
    return (M ** 2).sum()


def path_hoyer(layers, acts):
    """Bounded Hoyer sparsity on the input-output path matrix M = |W_L|...|W_1|.
    Penalty = 1 - normalized_hoyer(M.flatten()) ∈ [0,1]."""
    M = _path_matrix(layers)
    if M is None:
        return torch.tensor(0.0)
    flat = M.flatten()
    n = float(flat.numel())
    l1 = flat.sum() + 1e-12
    l2 = torch.sqrt((flat ** 2).sum() + 1e-12)
    sn = n ** 0.5
    h = (sn - l1 / l2) / (sn - 1.0 + 1e-12)
    return 1.0 - h


def path_entropy(layers, acts):
    """Shannon entropy of normalised path mass — minimising concentrates flow
    onto a few dominant paths, which on this task means k=4 channels."""
    M = _path_matrix(layers)
    if M is None:
        return torch.tensor(0.0)
    flat = M.flatten() + 1e-12
    p = flat / flat.sum()
    return -(p * torch.log(p)).sum()


def neuron_throughput(layers, acts):
    """For each hidden neuron h, throughput_h = (sum |incoming|) * (sum |outgoing|).
    Penalise sum_h throughput_h^2 — quadratic pressure on neurons that act as
    'super-hubs' funnelling lots of signal."""
    weights = _linear_weights(layers)
    res = 0.0
    # Each pair of consecutive layers (W_l, W_{l+1}) shares a hidden layer.
    # W_l has shape (h, prev); W_{l+1} has shape (next, h). So per-neuron throughput
    # uses W_l.abs().sum(dim=1) (incoming) and W_{l+1}.abs().sum(dim=0) (outgoing).
    for i in range(len(weights) - 1):
        incoming = weights[i].abs().sum(dim=1)         # (h,)
        outgoing = weights[i + 1].abs().sum(dim=0)     # (h,)
        res = res + ((incoming * outgoing) ** 2).sum()
    return res


def path_hoyer_layerwise(layers, acts):
    """Bounded Hoyer sparsity applied to every prefix path matrix
    M_l = |W_l| ... |W_1|, summed across depths. Forces sparse signal flow at
    every layer rather than only at the global input-output map."""
    weights = _linear_weights(layers)
    if not weights:
        return torch.tensor(0.0)
    res = 0.0
    M = weights[0].abs()
    flats = [M.flatten()]
    for w in weights[1:]:
        M = w.abs() @ M
        flats.append(M.flatten())
    for flat in flats:
        n = float(flat.numel())
        l1 = flat.sum() + 1e-12
        l2 = torch.sqrt((flat ** 2).sum() + 1e-12)
        sn = n ** 0.5
        h = (sn - l1 / l2) / (sn - 1.0 + 1e-12)
        res = res + (1.0 - h)
    return res


def neuron_throughput_l1(layers, acts):
    """Linear NeuronThroughput: sum of incoming·outgoing magnitudes per hidden
    neuron (no squaring). Linear pressure pushes harder for individual zeros
    than the quadratic version, which spreads pressure away from large values."""
    weights = _linear_weights(layers)
    res = 0.0
    for i in range(len(weights) - 1):
        incoming = weights[i].abs().sum(dim=1)
        outgoing = weights[i + 1].abs().sum(dim=0)
        res = res + (incoming * outgoing).sum()
    return res


def log_throughput(layers, acts):
    """Sub-linear NeuronThroughput: sum log(1 + incoming·outgoing). Diminishing
    returns on high-throughput neurons — between L0 (count) and L1 (linear)
    pressure, encourages a sparse support of active neurons."""
    weights = _linear_weights(layers)
    res = 0.0
    for i in range(len(weights) - 1):
        incoming = weights[i].abs().sum(dim=1)
        outgoing = weights[i + 1].abs().sum(dim=0)
        res = res + torch.log1p(incoming * outgoing).sum()
    return res


def row_disp_cv(layers, acts):
    """Coefficient-of-variation row dispersion. Penalty = 1/(1 + cv²) where
    cv = std(row L2 norms) / mean(row L2 norms). Scale-invariant — fixes the
    RowDispersion blow-up exploit."""
    res = 0.0
    for w in _linear_weights(layers):
        norms = w.norm(dim=1)
        cv = norms.std(unbiased=False) / (norms.mean() + 1e-8)
        res = res + 1.0 / (1.0 + cv ** 2)
    return res


EXOTIC_REGULARIZERS = {
    # v1 — original 10
    'hoyer': hoyer,
    'norm_entropy': norm_entropy,
    'nuclear': nuclear,
    'l_half': l_half,
    'inv_kurt': inv_kurt,
    'cos_repulse': cos_repulse,
    'jac_frob': jac_frob,
    'act_decorr': act_decorr,
    'eig_entropy': eig_entropy,
    'ternary': ternary,
    # v2 — refined replacements for v1 underperformers
    'hoyer_bounded': hoyer_bounded,
    'norm_entropy_anchored': norm_entropy_anchored,
    'jac_frob_norm': jac_frob_norm,
    'act_decorr_cov': act_decorr_cov,
    'eff_rank_target': eff_rank_target,
    # v2 — new exotic regularisers
    'block_stripe': block_stripe,
    'spectral_gap': spectral_gap,
    'path_l1': path_l1,
    'row_dispersion': row_dispersion,
    'commutator': commutator,
    # v3 — new indirect regularisers
    'path_l2': path_l2,
    'path_hoyer': path_hoyer,
    'path_entropy': path_entropy,
    'neuron_throughput': neuron_throughput,
    'row_disp_cv': row_disp_cv,
    'path_hoyer_layerwise': path_hoyer_layerwise,
    'neuron_throughput_l1': neuron_throughput_l1,
    'log_throughput': log_throughput,
}
