# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "matplotlib==3.10.8"
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.func import functional_call, jvp
from torchvision.datasets import MNIST

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_printoptions(precision=4, sci_mode=False)
device = "cpu"  # every experiment here is laptop-sized
torch.set_num_threads(1)  # tiny matmuls: one thread is fastest and keeps outputs reproducible


def load_mnist(train: bool, n: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Flattened MNIST with pixels in [0, 1] (downloads ~11 MB to ./data on first run)."""
    ds = MNIST("./data", train=train, download=True)
    x, y = ds.data.reshape(-1, 784).float() / 255.0, ds.targets
    return (x[:n], y[:n]) if n else (x, y)


X_train, y_train = load_mnist(train=True, n=10_000)   # 10k images per task keeps CPU runs short
X_test, y_test = load_mnist(train=False)
perm_B = torch.randperm(784)                         # Task B: the same digits, pixels shuffled
print(f"torch {torch.__version__} | train {tuple(X_train.shape)} | test {tuple(X_test.shape)}")

# %% Forgetting: train on Task A, then plain SGD on Task B
class MLP(nn.Module):
    """784 -> 256 -> 256 -> 10 ReLU MLP without biases, so every layer is a pure y = W x."""

    def __init__(self, sizes: tuple[int, ...] = (784, 256, 256, 10), seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(nn.Linear(i, o, bias=False) for i, o in zip(sizes[:-1], sizes[1:]))

    def forward(self, x: torch.Tensor, return_acts: bool = False):
        acts = []                                        # acts[l] = input to layer l
        for l, layer in enumerate(self.layers):
            acts.append(x)
            x = layer(x)
            if l < len(self.layers) - 1:
                x = F.relu(x)
        return (x, acts) if return_acts else x


def train(model: MLP, X: torch.Tensor, y: torch.Tensor, epochs: int = 5, lr: float = 0.1,
          penalty=None, grad_hook=None, replay=None, seed: int = 0) -> MLP:
    """Momentum SGD (lr decays linearly to 0) with optional extra loss, gradient surgery, or replay."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    total_steps = epochs * -(-len(X) // 64)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / total_steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(64):
            xb, yb = X[idx], y[idx]
            if replay is not None:                      # mix 32 stored old examples into each batch
                r = torch.randint(len(replay[0]), (32,), generator=gen)
                xb, yb = torch.cat([xb, replay[0][r]]), torch.cat([yb, replay[1][r]])
            loss = F.cross_entropy(model(xb), yb) + (penalty(model) if penalty else 0.0)
            opt.zero_grad(); loss.backward()
            if grad_hook:
                grad_hook(model)
            opt.step(); sched.step()
    return model


@torch.no_grad()
def accuracy(model: MLP, X: torch.Tensor, y: torch.Tensor) -> float:
    return (model(X).argmax(-1) == y).float().mean().item()


XA_tr, XB_tr, XA_te, XB_te = X_train, X_train[:, perm_B], X_test, X_test[:, perm_B]
model_A = train(MLP(), XA_tr, y_train)
model_SGD = train(copy.deepcopy(model_A), XB_tr, y_train)
theta_A = torch.cat([p.flatten() for p in model_A.parameters()])
theta_B = torch.cat([p.flatten() for p in model_SGD.parameters()])
print(f"parameters: {theta_A.numel():,}")
print(f"after Task A : Task A acc {accuracy(model_A, XA_te, y_test):.3f}")
print(f"after Task B : Task A acc {accuracy(model_SGD, XA_te, y_test):.3f} | Task B acc {accuracy(model_SGD, XB_te, y_test):.3f}")
print(f"relative step ||dtheta|| / ||theta_A|| = {(theta_B - theta_A).norm() / theta_A.norm():.3f}")

# %% Taylor check: is forgetting really 1/2 dtheta^T F dtheta?
params_A = {k: v.detach() for k, v in model_A.named_parameters()}
delta = {k: v.detach() - params_A[k] for k, v in model_SGD.named_parameters()}
Xa, ya = XA_tr[:2000], y_train[:2000]


def loss_at(p: dict) -> torch.Tensor:
    return F.cross_entropy(functional_call(model_A, p, (Xa,)), ya)


# Fisher quadratic form without ever building F: push dtheta through the network (a JVP) to get
# the logit change dz, then dtheta^T F dtheta = E_x[ dz^T (diag p - p p^T) dz ].
z, dz = jvp(lambda p: functional_call(model_A, p, (Xa,)), (params_A,), (delta,))
p_A = z.softmax(-1)
fisher_form = ((p_A * dz**2).sum(-1) - (p_A * dz).sum(-1) ** 2).mean().item()
grad_term = jvp(loss_at, (params_A,), (delta,))[1].item()                      # g^T dtheta
hess_form = jvp(lambda p: jvp(loss_at, (p,), (delta,))[1], (params_A,), (delta,))[1].item()
print(f"g.dtheta = {grad_term:.4f} | dtheta^T H dtheta = {hess_form:.2f} | dtheta^T F dtheta = {fisher_form:.2f}")

print(f"{'t':>5} {'measured dL_A':>14} {'measured KL':>12} {'1/2 t^2 F-form':>15}")
for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    p_t = {k: params_A[k] + t * delta[k] for k in params_A}
    with torch.no_grad():
        dL = (loss_at(p_t) - loss_at(params_A)).item()
        kl = F.kl_div(functional_call(model_A, p_t, (Xa,)).log_softmax(-1), p_A, reduction="batchmean").item()
    print(f"{t:5.2f} {dL:14.5f} {kl:12.5f} {0.5 * t**2 * fisher_form:15.5f}")

# %% True vs empirical Fisher
@torch.no_grad()
def fisher_factors(model: MLP, x: torch.Tensor, y: torch.Tensor | None = None):
    """Per-layer factors with grad_W = g a^T. True Fisher (y=None): one weighted row per class,
    sqrt(p_c)(e_c - p). Empirical Fisher: one row per example, (e_y - p) at the real label."""
    logits, acts = model(x, return_acts=True)
    p = logits.softmax(-1)
    if y is None:
        g = p.sqrt().unsqueeze(-1) * (torch.eye(10) - p.unsqueeze(1))       # (N, 10, 10)
    else:
        g = (F.one_hot(y, 10).float() - p).unsqueeze(1)                     # (N, 1, 10)
    sigs = [None] * len(model.layers)
    for l in reversed(range(len(model.layers))):                            # manual backprop of g
        sigs[l] = g
        if l > 0:
            g = (g @ model.layers[l].weight) * (acts[l] > 0).unsqueeze(1)
    return acts, sigs


def diag_fisher(model: MLP, x: torch.Tensor, y: torch.Tensor | None = None) -> list[torch.Tensor]:
    """diag F for every weight matrix: E[(g a^T)^2] = E[g^2 (a^2)^T], no per-sample gradients stored."""
    acts, sigs = fisher_factors(model, x, y)
    return [torch.einsum("nro,ni->oi", s**2, a**2) / len(x) for a, s in zip(acts, sigs)]


x_fit, y_fit = XA_tr[:960], y_train[:960]                                  # data all three models trained on
checkpoints = {"early (15 steps)": train(MLP(), x_fit, y_fit, epochs=1), "Task A optimum": model_A,
               "memorised (100 epochs)": train(MLP(), x_fit, y_fit, epochs=100)}
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
print(f"{'checkpoint':>22} {'train acc':>9} {'tr(F_emp)/tr(F_true)':>21} {'corr(log diag)':>15}")
for ax, (name, m) in zip(axes, checkpoints.items()):
    Ft = torch.cat([f.flatten() for f in diag_fisher(m, x_fit)])
    Fe = torch.cat([f.flatten() for f in diag_fisher(m, x_fit, y_fit)])
    keep = (Ft > 0) & (Fe > 0)                     # drop weights on always-black border pixels
    lt, le = Ft[keep].log10(), Fe[keep].log10()
    corr = torch.corrcoef(torch.stack([lt, le]))[0, 1].item()
    print(f"{name:>22} {accuracy(m, x_fit, y_fit):9.3f} {(Fe.sum() / Ft.sum()).item():21.3f} {corr:15.3f}")
    sub = torch.randperm(len(lt))[:4000]
    ax.scatter(lt[sub], le[sub], s=2, alpha=0.3)
    lim = [min(lt.min(), le.min()).item(), max(lt.max(), le.max()).item()]
    ax.plot(lim, lim, "k--", lw=1, label="F_emp = F_true")
    ax.set(title=name, xlabel="log10 diag F_true", ylabel="log10 diag F_emp")
    ax.legend(loc="upper left")
plt.tight_layout(); plt.show()

# %% Spectrum cliff: a few stiff directions, a vast flat runway
@torch.no_grad()
def fisher_eigenvalues(model: MLP, x: torch.Tensor) -> torch.Tensor:
    """Nonzero eigenvalues of the true Fisher via the small Gram matrix K = G G^T / N.
    Per-sample gradients are outer products g a^T, so <g a^T, g' a'^T> = (g.g')(a.a')."""
    acts, sigs = fisher_factors(model, x)
    n, r = sigs[0].shape[:2]
    K = torch.zeros(n * r, n * r, dtype=torch.float64)
    for a, s in zip(acts, sigs):
        S = s.reshape(n * r, -1).double()
        AA = (a.double() @ a.double().T).repeat_interleave(r, 0).repeat_interleave(r, 1)
        K += (S @ S.T) * AA
    return torch.linalg.eigvalsh(K / n).flip(0).clamp_min(0)


ENERGY = 0.99                                   # one energy threshold for every subspace in this post
eig = fisher_eigenvalues(model_A, XA_tr[:400])
cum = eig.cumsum(0) / eig.sum()
print(f"Fisher: {theta_A.numel():,} parameters; top-k eigen-directions holding x% of trace(F)")
for frac in [0.5, 0.9, 0.99]:
    print(f"  {frac:.0%} of trace in top {int((cum < frac).sum()) + 1} directions")

with torch.no_grad():
    _, acts_A = model_A(XA_tr[:2000], return_acts=True)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].semilogy(eig[:300].numpy(), ".", ms=3)
axes[0].set(title="True Fisher eigenvalues (Task A)", xlabel="rank", ylabel="eigenvalue")
for l, a in enumerate(acts_A):
    sv = torch.linalg.svdvals(a)
    energy = (sv**2).cumsum(0) / (sv**2).sum()
    k = int((energy < ENERGY).sum()) + 1
    print(f"  layer {l + 1} input: {k:3d} of {a.shape[1]} directions hold {ENERGY:.0%} of Task A activation energy")
    axes[1].semilogy((sv / sv[0]).numpy(), label=f"layer {l + 1} input (k={k} of {a.shape[1]})")
axes[1].set(title="Singular values of Task A activations", xlabel="rank", ylabel="sigma / sigma_max")
axes[1].legend(); plt.tight_layout(); plt.show()

# %% 2D tilted valley: SGD vs diagonal EWC vs full Fisher vs projection
c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
R = np.array([[c, -s], [s, c]])
H_A = R @ np.diag([1.0, 100.0]) @ R.T          # flat along (1,1), stiff along (-1,1); Task A optimum at 0
b = np.array([2.0, 1.0])                       # Task B: isotropic bowl centred at b
L_A = lambda th: 0.5 * th @ H_A @ th
L_B = lambda th: 0.5 * np.sum((th - b) ** 2)
print("full Fisher H_A =\n", H_A.round(2), "\ndiag(H_A) =", np.diag(H_A).round(2), "<- the diagonal looks perfectly round")

u_flat = R[:, 0]
methods = {                                     # gradient of each method's Task-B objective
    "plain SGD": lambda th: th - b,
    "diagonal EWC (lam=0.026)": lambda th: th - b + 0.026 * np.diag(H_A) * th,
    "full-Fisher EWC (lam=1)": lambda th: th - b + 1.0 * H_A @ th,
    "null-space projection": lambda th: u_flat * (u_flat @ (th - b)),   # keep only the flat component
}
gx, gy = np.meshgrid(np.linspace(-0.5, 2.5, 200), np.linspace(-0.75, 1.75, 200))
pts = np.stack([gx, gy], -1)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.contour(gx, gy, 0.5 * np.einsum("...i,ij,...j->...", pts, H_A, pts), levels=[0.1, 0.5, 2, 8], colors="tab:red", alpha=0.6)
ax.contour(gx, gy, 0.5 * ((pts - b) ** 2).sum(-1), levels=[0.1, 0.5, 1.5, 3], colors="tab:blue", alpha=0.4)
print(f"{'method':>26} {'L_A (forgetting)':>17} {'L_B':>7}")
for name, grad in methods.items():
    th, path = np.zeros(2), [np.zeros(2)]
    for _ in range(3000):
        th = th - 0.009 * grad(th); path.append(th)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], lw=2, label=name)
    print(f"{name:>26} {L_A(th):17.3f} {L_B(th):7.3f}")
ax.plot(*b, "b*", ms=12); ax.plot(0, 0, "r*", ms=12)
ax.set(title="Task A valley (red) vs Task B bowl (blue)", xlabel="theta_1", ylabel="theta_2", aspect="equal")
ax.legend(loc="lower right", fontsize=8); plt.show()

# %% Diagonal EWC on Permuted MNIST (true vs empirical Fisher)
def ewc_penalty(fisher: list[torch.Tensor], anchor: MLP, lam: float):
    """lam/2 * sum_i F_ii (theta_i - theta_A,i)^2 : a diagonal quadratic model of Task A's loss."""
    anchors = [p.detach().clone() for p in anchor.parameters()]
    return lambda m: 0.5 * lam * sum((f * (p - a) ** 2).sum() for f, p, a in zip(fisher, m.parameters(), anchors))


F_true = diag_fisher(model_A, XA_tr[:1000])
F_emp = diag_fisher(model_A, XA_tr[:1000], y_train[:1000])
LAM = 1_000.0
results = {"plain SGD": model_SGD}
results["EWC, true Fisher"] = train(copy.deepcopy(model_A), XB_tr, y_train, penalty=ewc_penalty(F_true, model_A, LAM))
results["EWC, empirical Fisher"] = train(copy.deepcopy(model_A), XB_tr, y_train, penalty=ewc_penalty(F_emp, model_A, LAM))
print(f"lambda = {LAM:,.0f} | sum diag F_true = {sum(f.sum() for f in F_true):.3f} | sum diag F_emp = {sum(f.sum() for f in F_emp):.3f}")
print(f"{'method':>22} {'Task A acc':>11} {'Task B acc':>11}")
for name, m in results.items():
    print(f"{name:>22} {accuracy(m, XA_te, y_test):11.3f} {accuracy(m, XB_te, y_test):11.3f}")

# %% Fisher projection: remove the stiffest Fisher directions
@torch.no_grad()
def fisher_eigenbasis(model: MLP, x: torch.Tensor, energy: float = 0.99) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Top eigenvectors of the true Fisher, without ever forming the P x P matrix.
    Eigendecompose the small Gram matrix K = G G^T / N, then map back with u_i = G^T v_i / sqrt(N lambda_i)."""
    acts, sigs = fisher_factors(model, x)
    n, r = sigs[0].shape[:2]
    S = [s.reshape(n * r, -1) for s in sigs]
    A = [a.repeat_interleave(r, 0) for a in acts]
    K = sum((s.double() @ s.double().T) * (a.double() @ a.double().T) for s, a in zip(S, A)) / n
    lam, V = torch.linalg.eigh(K)
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    k = int((lam.cumsum(0) / lam.sum() < energy).sum()) + 1       # directions holding `energy` of tr(F)
    Vk = V[:, :k].float()
    # one layer's slice of G^T v is sum_r v_r s_r a_r^T, i.e. (S * v)^T A
    blocks = [torch.einsum("rk,ro,ri->koi", Vk, s, a).reshape(k, -1) for s, a in zip(S, A)]
    U = torch.cat(blocks, 1) / (n * lam[:k]).sqrt().float()[:, None]
    return lam[:k].float(), U, lam.sum().item()


def fisher_projection_hook(U: torch.Tensor):
    """g <- (I - U U^T) g on the full parameter vector: remove the stiffest Fisher directions."""
    def hook(model: MLP) -> None:
        params = list(model.parameters())
        g = torch.cat([p.grad.flatten() for p in params])
        g -= U.T @ (U @ g)
        torch.nn.utils.vector_to_parameters(g, [p.grad for p in params])
    return hook


def fisher_form(model_from: MLP, model_to: MLP, x: torch.Tensor) -> float:
    """dtheta^T F dtheta for the step model_from -> model_to, with one JVP (as in the Taylor check)."""
    p0 = {k: v.detach() for k, v in model_from.named_parameters()}
    d = {k: v.detach() - p0[k] for k, v in model_to.named_parameters()}
    z, dz = jvp(lambda p: functional_call(model_from, p, (x,)), (p0,), (d,))
    p = z.softmax(-1)
    return ((p * dz**2).sum(-1) - (p * dz).sum(-1) ** 2).mean().item()


lam, U, trace = fisher_eigenbasis(model_A, XA_tr[:300])
k90 = int((lam.cumsum(0) / trace < 0.90).sum()) + 1
print(f"Fisher from 300 images: k = {k90} directions hold 90% of tr(F), {len(lam)} hold 99% | "
      f"max |U U^T - I| = {(U @ U.T - torch.eye(len(lam))).abs().max():.1e}")
runs = {"plain SGD": model_SGD}
for k in (k90, len(lam)):
    runs[f"Fisher projection, k={k}"] = train(copy.deepcopy(model_A), XB_tr, y_train, grad_hook=fisher_projection_hook(U[:k]))
print(f"{'method':>28} {'dtheta^T F dtheta':>18} {'Task A acc':>11} {'Task B acc':>11}")
fig, ax = plt.subplots(figsize=(7, 4))
for name, m in runs.items():
    print(f"{name:>28} {fisher_form(model_A, m, Xa):18.3f} {accuracy(m, XA_te, y_test):11.3f} {accuracy(m, XB_te, y_test):11.3f}")
    delta = torch.cat([q.detach().flatten() for q in m.parameters()]) - theta_A.detach()
    ax.plot(np.arange(1, len(lam) + 1), (0.5 * lam * (U @ delta) ** 2).cumsum(0).numpy(), label=name)
ax.set(xlabel="Fisher eigen-direction (stiffest first)", ylabel="cumulative 1/2 lambda_i c_i^2",
       title="Where each update's predicted forgetting comes from")
ax.legend(); plt.tight_layout(); plt.show()

# %% Activation null-space projection (GPM-style)
@torch.no_grad()
def activation_bases(model: MLP, x: torch.Tensor, threshold: float = ENERGY) -> list[torch.Tensor]:
    """Per layer: top-k left singular vectors of the Task A inputs holding `threshold` of the energy."""
    _, acts = model(x, return_acts=True)
    bases = []
    for a in acts:
        U, sv, _ = torch.linalg.svd(a.T, full_matrices=False)      # a.T: (in_dim, n_samples)
        k = int(((sv**2).cumsum(0) / (sv**2).sum() < threshold).sum()) + 1
        bases.append(U[:, :k])
    return bases


def null_space_hook(bases: list[torch.Tensor]):
    """grad_W <- grad_W (I - U U^T): updates can no longer touch Task A's input subspace."""
    def hook(model: MLP) -> None:
        for layer, U in zip(model.layers, bases):
            layer.weight.grad -= (layer.weight.grad @ U) @ U.T
    return hook


bases_A = activation_bases(model_A, XA_tr[:2000])
results["null-space projection"] = train(copy.deepcopy(model_A), XB_tr, y_train, grad_hook=null_space_hook(bases_A))
with torch.no_grad():
    _, acts_te = model_A(XA_te, return_acts=True)
    for l, U in enumerate(bases_A):
        W0 = model_A.layers[l].weight
        dW_sgd, dW_proj = (m.layers[l].weight - W0 for m in (model_SGD, results["null-space projection"]))
        out_change = (acts_te[l] @ dW_proj.T).norm() / (acts_te[l] @ W0.T).norm()
        print(f"layer {l + 1}: k={U.shape[1]:3d}/{U.shape[0]} | ||dW U||/||dW||  SGD {(dW_sgd @ U).norm() / dW_sgd.norm():.3f}"
              f"  projected {(dW_proj @ U).norm() / dW_proj.norm():.1e} | Task A output change {out_change:.3f}")
print(f"\n{'method':>22} {'Task A acc':>11} {'Task B acc':>11} {'average':>8}")
for name, m in results.items():
    a, b_ = accuracy(m, XA_te, y_test), accuracy(m, XB_te, y_test)
    print(f"{name:>22} {a:11.3f} {b_:11.3f} {(a + b_) / 2:8.3f}")

# %% Class-incremental twist: single-head Split-MNIST, digits 0-4 then 5-9
a_tr, b_tr, a_te, b_te = y_train < 5, y_train >= 5, y_test < 5, y_test >= 5
ci_A = train(MLP(seed=1), X_train[a_tr], y_train[a_tr])
XA_ci, yA_ci = X_train[a_tr], y_train[a_tr]
n_buf = int(0.02 * len(XA_ci))                                 # 2% replay budget
ci = {
    "plain SGD": {},
    "EWC, true Fisher": {"penalty": ewc_penalty(diag_fisher(ci_A, XA_ci[:1000]), ci_A, LAM)},
    "null-space projection": {"grad_hook": null_space_hook(activation_bases(ci_A, XA_ci[:2000]))},
    f"replay ({n_buf} stored)": {"replay": (XA_ci[:n_buf], yA_ci[:n_buf])},
}
fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
print(f"after Task A: digits 0-4 acc {accuracy(ci_A, X_test[a_te], y_test[a_te]):.3f}")
print(f"{'method':>22} {'0-4 acc':>8} {'5-9 acc':>8} {'all 10':>7}")
for ax, (name, kw) in zip(axes, ci.items()):
    m = train(copy.deepcopy(ci_A), X_train[b_tr], y_train[b_tr], **kw)
    print(f"{name:>22} {accuracy(m, X_test[a_te], y_test[a_te]):8.3f} "
          f"{accuracy(m, X_test[b_te], y_test[b_te]):8.3f} {accuracy(m, X_test, y_test):7.3f}")
    with torch.no_grad():
        pred = m(X_test[a_te]).argmax(-1)
    ax.bar(range(10), torch.bincount(pred, minlength=10).numpy(), color=["tab:green"] * 5 + ["tab:red"] * 5)
    ax.set(title=name, xlabel="predicted class", xticks=range(10))
axes[0].set_ylabel("count on digit 0-4 test images")
plt.tight_layout(); plt.show()

# %% Subspace budget: 8 permuted tasks with GPM
@torch.no_grad()
def grow_bases(model: MLP, x: torch.Tensor, bases: list[torch.Tensor], threshold: float = ENERGY) -> list[torch.Tensor]:
    """GPM update: add just enough new directions that old + new bases capture `threshold` of this task's energy."""
    _, acts = model(x, return_acts=True)
    new_bases = []
    for a, U in zip(acts, bases):
        R = a.T
        total, captured = (R**2).sum(), ((U.T @ R) ** 2).sum()
        Ur, sv, _ = torch.linalg.svd(R - U @ (U.T @ R), full_matrices=False)
        k = int(((captured + (sv**2).cumsum(0)) / total < threshold).sum()) + 1 if captured / total < threshold else 0
        new_bases.append(torch.linalg.qr(torch.cat([U, Ur[:, :k]], 1))[0] if k else U)
    return new_bases


perms = [torch.arange(784)] + [torch.randperm(784) for _ in range(7)]
gpm, sgd = MLP(seed=2), MLP(seed=2)
bases = [torch.zeros(d, 0) for d in (784, 256, 256)]
rows = []
for t, pm in enumerate(perms):
    hook = null_space_hook(bases) if t > 0 else None
    gpm = train(gpm, X_train[:, pm], y_train, grad_hook=hook)
    sgd = train(sgd, X_train[:, pm], y_train)
    bases = grow_bases(gpm, X_train[:2000, pm], bases)
    free = [U.shape[0] - U.shape[1] for U in bases]
    acc = lambda m, i: accuracy(m, X_test[:, perms[i]], y_test)
    rows.append((t + 1, *free, acc(gpm, t), acc(gpm, 0), acc(sgd, t), acc(sgd, 0)))
print(f"{'task':>4} {'free L1':>7} {'free L2':>7} {'free L3':>7} | {'GPM new':>7} {'GPM task1':>9} | {'SGD new':>7} {'SGD task1':>9}")
for r in rows:
    print(f"{r[0]:4d} {r[1]:7d} {r[2]:7d} {r[3]:7d} | {r[4]:7.3f} {r[5]:9.3f} | {r[6]:7.3f} {r[7]:9.3f}")
rows = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for j, name in enumerate(["layer 1 (784)", "layer 2 (256)", "layer 3 (256)"]):
    axes[0].plot(rows[:, 0], rows[:, 1 + j] / [784, 256, 256][j], "o-", label=name)
axes[0].set(title="Free (unprotected) fraction of each layer's input space", xlabel="after task", ylabel="free fraction", ylim=(0, 1.05))
axes[1].plot(rows[:, 0], rows[:, 4], "o-", label="GPM: newest task"); axes[1].plot(rows[:, 0], rows[:, 5], "s--", label="GPM: task 1")
axes[1].plot(rows[:, 0], rows[:, 6], "o-", label="SGD: newest task"); axes[1].plot(rows[:, 0], rows[:, 7], "s--", label="SGD: task 1")
axes[1].set(title="Stability bought with plasticity", xlabel="after task", ylabel="test accuracy")
axes[0].legend(); axes[1].legend(); plt.tight_layout(); plt.show()
