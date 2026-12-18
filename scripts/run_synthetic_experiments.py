"""Run the synthetic compressor/clipping suite and the certified-schedule comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
from scipy import optimize, sparse
import torch

from deco_experiments.data import ClientStreams, synthetic_heterogeneous_client_streams
from deco_experiments.math.compressors import make_compressor, compressor_residual_alpha
from deco_experiments.math.graphs import make_graph
from deco_experiments.math.potentials import Potential
from deco_experiments.runners.online import run_online_regression, gamma_star_stoch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/synthetic_suite"
RUN_FINGERPRINT = ""


def write_json(path, value):
    def finite(item):
        if isinstance(item, float) and not math.isfinite(item): return None
        if isinstance(item, dict): return {k:finite(v) for k,v in item.items()}
        if isinstance(item, list): return [finite(v) for v in item]
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(finite(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def clients_from_arrays(x, y, n):
    m = len(y) // n * n
    return ClientStreams([x[i:m:n] for i in range(n)], [y[i:m:n] for i in range(n)])


def synthetic_problem(*, agents, rounds, dimension, seed, center_scale=1.5, noise_std=0.03):
    original, old_u, _ = synthetic_heterogeneous_client_streams(num_clients=agents,num_rounds=rounds,num_features=dimension,center_scale=center_scale,noise_std=noise_std,seed=seed)
    u = old_u.double() / old_u.double().norm()
    xs, ys = [], []
    for x, y in zip(original.xs, original.ys):
        noise = (y - x.mv(old_u)).double()
        normalized = x.double() / x.double().norm(dim=1,keepdim=True).clamp_min(1.0)
        xs.append(normalized)
        ys.append(normalized.mv(u) + noise)
    return ClientStreams(xs,ys), u


def fit_lad(x, y):
    a, b = x.numpy(), y.numpy()
    m, d = a.shape
    constraints = sparse.vstack((sparse.hstack((a, -sparse.eye(m))), sparse.hstack((-a, -sparse.eye(m)))), format="csc")
    solution = optimize.linprog(np.r_[np.zeros(d), np.ones(m)/m], A_ub=constraints, b_ub=np.r_[b, -b], bounds=[(None, None)]*d + [(0,None)]*m, method="highs")
    if not solution.success:
        raise RuntimeError(solution.message)
    return torch.from_numpy(solution.x[:d]), {"solver":"scipy.optimize.linprog/HiGHS", "status":solution.message, "objective":float(solution.fun), "norm":float(np.linalg.norm(solution.x[:d])), "weights":solution.x[:d].tolist()}


def run_one(group, dataset, seed, label, clients, comparator, *, compressor=None, method="deco_ef", potential="exponential", gamma=0.5, schedule=None, eta=1.0, radius=None, clip=True, graph="ring", extra=None, resume=True):
    path = RESULTS / group / dataset / f"s{seed:02d}_{label}"
    if resume and path.with_suffix(".json").exists():
        saved = json.loads(path.with_suffix(".json").read_text())
        if saved.get("fingerprint") == RUN_FINGERPRINT:
            return saved
    torch.manual_seed(seed + 100000)
    config = {"group":group,"dataset":dataset,"seed":seed,"label":label,"method":method,"potential":potential,"epsilon":1.0,"gamma":gamma,"schedule":schedule or {"kind":"constant","q":1},"eta0":eta,"radius":radius,"clip_query":clip,"graph":graph,"agents":clients.num_clients,"dimension":clients.num_features,"compressor":compressor or {"name":"uniform_quantization","b":4}}
    weights = make_graph(graph, clients.num_clients, dtype=torch.float64)
    output = run_online_regression(clients, comparator, method=method, graph_weights=weights.weights, compressor=make_compressor(config["compressor"]), potential=Potential(name=potential,clip_query=clip), gamma=gamma, schedule=config["schedule"], eta0=eta, l2_radius=radius)
    summary = {**output.summary, **config, "spectral_gap":float(weights.metadata["spectral_gap"]), "fingerprint":RUN_FINGERPRINT, **(extra or {})}
    summary["status"] = "complete" if math.isfinite(summary["network_regret"]) else "nonfinite"
    if summary["status"] == "nonfinite":
        summary["first_nonfinite_round"] = next(m.round for m in output.metrics if not math.isfinite(m.network_regret))
    path.parent.mkdir(parents=True,exist_ok=True)
    trace = {k:np.array([getattr(m,k) for m in output.metrics]) for k in ("round","network_regret","cumulative_network_loss","cumulative_comparator_loss","transmitted_bits","gossip_substeps","clipped_queries","query_correction_sum","query_correction_max","disagreement")}
    np.savez_compressed(path.with_suffix(".npz"), **trace)
    write_json(path.with_suffix(".json"), summary)
    print(f"{group}/{dataset}/s{seed}/{label}: R={summary['network_regret']:.5g}, bits={summary['transmitted_bits']}", flush=True)
    return summary


def synthetic_suite(config,resume):
    cfg=config["synthetic"]
    compressors={"quant4":{"name":"uniform_quantization","b":4},"quant2":{"name":"uniform_quantization","b":2},"topk":{"name":"topk","fraction":0.25},"randomk":{"name":"randomk","fraction":0.25},"sign":{"name":"scaled_sign"},"identity":{"name":"identity"}}
    for seed in range(config["seed_count"]):
        clients,comparator=synthetic_problem(**cfg,seed=seed)
        for name,compressor in compressors.items():
            alpha=compressor_residual_alpha(make_compressor(compressor),cfg["dimension"])
            common={"compressor":compressor,"potential":config["potential"],"gamma":0.5,"extra":{"alpha_bound":alpha,"comparator_norm":float(comparator.norm())},"resume":resume}
            run_one("synthetic","heterogeneous",seed,name,clients,comparator,**common)
            run_one("clipping","heterogeneous",seed,name+"_unclipped",clients,comparator,clip=False,**common)
            if alpha < 1:
                mu=float(make_graph("ring",cfg["agents"],dtype=torch.float64).metadata["spectral_gap"])
                safe_gamma=gamma_star_stoch(alpha,mu)
                run_one("synthetic","heterogeneous",seed,name+"_safe",clients,comparator,compressor=compressor,potential=config["potential"],gamma=safe_gamma,extra={"alpha_bound":alpha,"gamma_max":safe_gamma,"comparator_norm":float(comparator.norm())},resume=resume)


def certified_suite(config,resume):
    cfg=config["certified"]
    compressor={"name":"uniform_quantization","b":cfg["bits_per_coordinate"]}
    alpha=compressor_residual_alpha(make_compressor(compressor),cfg["dimension"])
    graph=make_graph("complete",cfg["agents"],dtype=torch.float64)
    mu=float(graph.metadata["spectral_gap"])
    gamma=gamma_star_stoch(alpha,mu)
    eta=1-gamma*mu/2
    c=-3/(2*math.log(eta))
    T=cfg["rounds"]
    budget=sum(math.ceil(c*t) for t in range(T))
    constants={"alpha_bound":alpha,"mu":mu,"gamma_max":gamma,"contraction":eta,"c":c,"comparator_norm":1.0,"linear_total_substeps":budget}
    write_json(RESULTS/"certified/constants.json",constants)
    for seed in range(config["seed_count"]):
        clients,u=synthetic_problem(agents=cfg["agents"],rounds=T,dimension=cfg["dimension"],seed=seed)
        common={"compressor":compressor,"potential":config["potential"],"gamma":gamma,"graph":"complete","extra":constants,"resume":resume}
        run_one("certified","heterogeneous",seed,"linear",clients,u,schedule={"kind":"linear","c":c,"offset":-1},**common)
        run_one("certified","heterogeneous",seed,"constant",clients,u,**common)
        run_one("certified","heterogeneous",seed,"matched_budget",clients,u,schedule={"kind":"budget","total":budget,"horizon":T},**common)
        run_one("certified","heterogeneous",seed,"gamma_half",clients,u,compressor=compressor,potential=config["potential"],gamma=0.5,graph="complete",extra=constants,resume=resume)


def main():
    global RUN_FINGERPRINT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=("all","synthetic","certified"),default="all")
    parser.add_argument("--no-resume",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    config=json.loads((ROOT/"configs/synthetic_suite.json").read_text())
    paths = sorted((ROOT/"deco_experiments").rglob("*.py")) + [Path(__file__), ROOT/"configs/synthetic_suite.json", ROOT/"uv.lock"]
    hashes = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    RUN_FINGERPRINT=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    write_json(RESULTS/"environment.json",{"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"numpy":np.__version__,"config":config,"fingerprint":RUN_FINGERPRINT,"input_sha256":hashes})
    if args.group in ("all","synthetic"):synthetic_suite(config,not args.no_resume)
    if args.group in ("all","certified"):certified_suite(config,not args.no_resume)

if __name__=="__main__":main()
