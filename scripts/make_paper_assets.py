"""Build the paper figures and tables from validated experiment traces."""
from __future__ import annotations

import json
import hashlib
import math
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    DATASET_LABELS, IEEE_BLUE, IEEE_ORANGE, IEEE_GREEN,
    IEEE_PURPLE, IEEE_GRAY, apply_paper_style, marker_positions, style_axis,
)

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results/synthetic_suite"
REAL_RESULTS=ROOT/"results/real_data"
RANDOM_RESULTS=ROOT/"results/randomk"
CURRENT_RANDOM=json.loads((RANDOM_RESULTS/"current.json").read_text())
SWEEP=REAL_RESULTS/"sweep"
FIGURES=ROOT/"figures"
TABLES=ROOT/"tables"
LABELS={"deco_exp":"DECO-EF (EXP)","deco_kt":"DECO-EF (KT)","uncompressed":"Uncompressed EXP","centralized":"Centralized EXP","dogd":"DOGD","dc_dogd":"DC-DOGD","choco_sgd":"CHOCO online","linear":"Linear schedule","constant":"One gossip step","matched_budget":"Uniform matched budget","gamma_half":r"One step, $\gamma=1/2$","quant4":"4-bit quantizer","quant2":"2-bit quantizer","topk":"Top-4","randomk":f"Random-{CURRENT_RANDOM['selected_k']}","sign":"Scaled sign","identity":"Identity"}
CURVE_STYLES={
    "deco_exp":(IEEE_ORANGE,"-","+"),
    "deco_kt":(IEEE_PURPLE,"--","D"),
    "dogd":(IEEE_BLUE,"-","o"),
    "dc_dogd":(IEEE_GREEN,"--","s"),
    "choco_sgd":(IEEE_GRAY,":","^"),
    "centralized":(IEEE_GRAY,":","x"),
    "linear":(IEEE_BLUE,"-","o"),
    "constant":(IEEE_PURPLE,"--","s"),
    "matched_budget":(IEEE_ORANGE,":","^"),
    "gamma_half":(IEEE_GREEN,"-.","D"),
}
SCHEDULE_PLOT_LABELS={
    "linear":"linear",
    "constant":"one step",
    "matched_budget":"equal budget",
    "gamma_half":r"one step, $\gamma=1/2$",
}
CONFIG=json.loads((ROOT/"configs/synthetic_suite.json").read_text())
REAL_CONFIG=json.loads((ROOT/"configs/real_data.json").read_text())


def load_runs(group,dataset,label):
    seed_count=REAL_CONFIG["seed_count"] if group == "real" else CONFIG["seed_count"]
    return [json.loads(run_path(group,dataset,label,seed).with_suffix(".json").read_text()) for seed in range(seed_count)]


def run_path(group,dataset,label,seed):
    if group in ("synthetic","clipping") and label in ("randomk","randomk_safe","randomk_unclipped"):
        root=RANDOM_RESULTS/CURRENT_RANDOM["result_directory"]
    else:
        root=REAL_RESULTS if group == "real" else RESULTS
    return root/group/dataset/f"s{seed:02d}_{label}"


def mean_sd(values):
    a=np.array([v for v in values if v is not None and math.isfinite(v)],dtype=float)
    if not len(a):return None,None
    scale=np.max(np.abs(a)) or 1
    return float(scale*np.mean(a/scale)),float(scale*np.std(a/scale,ddof=1)) if len(a)>1 else 0.0


def tex_num(value):
    if value is None:return "failure"
    if abs(value)>=1e5:
        mantissa,exponent=f"{value:.2e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    return f"{value:.2f}"


def tex_result(runs):
    mean,sd=mean_sd([r["network_regret"] for r in runs])
    return "$"+tex_num(mean)+r"\pm"+tex_num(sd)+"$"


def plot_curve(ax,group,dataset,label,*,xkey="round",average=False):
    runs=load_runs(group,dataset,label)
    traces=[np.load(run_path(group,dataset,label,r["seed"]).with_suffix(".npz")) for r in runs]
    x=traces[0][xkey]
    if xkey=="transmitted_bits":x=x/1e6
    y=np.stack([t["network_regret"]/(t["round"] if average else 1) for t in traces])
    mean=y.mean(0);sd=y.std(0,ddof=1)
    color,linestyle,marker=CURVE_STYLES[label]
    ax.plot(x,mean,label=SCHEDULE_PLOT_LABELS.get(label,LABELS[label]),color=color,linestyle=linestyle,
            marker=marker,markevery=marker_positions(x,count=10),markersize=3.2,
            markeredgewidth=.55,markeredgecolor=color,markerfacecolor="white",
            linewidth=.95)
    ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.13,linewidth=0)


def rate_sweep_figure(environment):
    for path,digest in environment["input_sha256"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    rates=np.array(environment["eta_grid"])
    methods=environment["config"]["methods"]
    datasets=environment["datasets"]
    seed_count=environment["seed_count"]
    report={"fingerprint":environment["fingerprint"],
            "run_count":0,"nonfinite_run_count":0,"eta_grid":rates.tolist(),"datasets":{},
            "display":{"rule":"Upper regret limit = five times the lowest plotted mean cumulative loss minus the common mean comparator loss; lower limit = 0.8 times the lowest plotted mean regret.",
                       "full_range_figure":"figures/real_regret_full.pdf","limits":{}}}
    row_count=math.ceil(len(datasets)/2)
    fig,axes=plt.subplots(row_count,2,figsize=(7.16,1.75*row_count),layout="constrained",squeeze=False)
    for panel,(ax,dataset) in enumerate(zip(axes.flat,datasets)):
        blocks=[json.loads((SWEEP/dataset/f"s{seed:02d}.json").read_text()) for seed in range(seed_count)]
        scores={method:np.empty((seed_count,len(rates))) for method in methods}
        selection=json.loads((REAL_RESULTS/"real"/dataset/"selection.json").read_text())
        assert selection["fingerprint"] == environment["fingerprint"]
        selected=selection["selected_index"]
        for seed,block in enumerate(blocks):
            assert block["fingerprint"] == environment["fingerprint"]
            assert block["dataset"] == dataset and block["seed"] == seed
            expected={(method,index) for method in methods for index in range(len(rates))}
            found={(run["method"],run["eta_index"]) for run in block["runs"]}
            assert found == expected and len(block["runs"]) == len(expected)
            with np.load(SWEEP/dataset/f"s{seed:02d}.npz") as traces:
                for run in block["runs"]:
                    method,index=run["method"],run["eta_index"]
                    assert run["eta0"] == rates[index]
                    prefix=f"{method}_eta{index:02d}__"
                    assert np.array_equal(traces[prefix+"round"],np.arange(1,run["rounds"]+1))
                    assert traces[prefix+"network_regret"][-1] == run["network_regret"]
                    assert int(traces[prefix+"transmitted_bits"][-1]) == run["transmitted_bits"]
                    assert not run["nonfinite_fields"]
                    scores[method][seed,index]=run["network_regret"]
                    report["run_count"] += 1
        summaries={}
        reference_runs=load_runs("real",dataset,"deco_exp")
        comparator_loss=float(np.mean([run["cumulative_comparator_loss"] for run in reference_runs]))
        for method in ("deco_exp","deco_kt"):
            mean,sd=mean_sd([run["network_regret"] for run in load_runs("real",dataset,method)])
            color,linestyle,_=CURVE_STYLES[method]
            ax.axhline(mean,label=LABELS[method],color=color,linestyle=linestyle,linewidth=.95)
            ax.fill_between(rates,mean-sd,mean+sd,color=color,alpha=.13,linewidth=0)
            summaries[method]={"mean":mean,"sample_sd":sd,"learning_rate_selected":False}
        for position,method in enumerate(methods):
            mean=scores[method].mean(0);sd=scores[method].std(0,ddof=1)
            assert np.isfinite(scores[method]).all() and np.all(mean-sd > 0)
            color,linestyle,marker=CURVE_STYLES[method]
            ax.plot(rates,mean,label=LABELS[method],color=color,linestyle=linestyle,
                    marker=marker,markevery=list(range(position,len(rates),3)),markersize=3.2,
                    markeredgewidth=.55,markeredgecolor=color,markerfacecolor="white",linewidth=.95)
            ax.fill_between(rates,mean-sd,mean+sd,color=color,alpha=.13,linewidth=0)
            index=selected[method]
            assert index == int(np.argmin(mean))
            assert rates[index] == selection["selected"][method]
            ax.plot(rates[index],mean[index],marker=marker,markersize=6.8-position*.8,
                    markerfacecolor=color,markeredgecolor=color,markeredgewidth=.55,linestyle="none",zorder=5+position)
            summaries[method]={"mean":mean.tolist(),"sample_sd":sd.tolist(),
                               "posthoc_selected_eta0":float(rates[index]),"posthoc_selected_index":index,
                               "posthoc_selected_mean":float(mean[index]),
                               "minimum_mean_on_displayed_grid":float(mean.min()),
                               "eta0_at_minimum_mean_on_displayed_grid":float(rates[mean.argmin()])}
        report["datasets"][dataset]=summaries
        minimum_regret=min(float(np.min(summary["mean"])) for summary in summaries.values())
        report["display"]["limits"][dataset]={
            "common_mean_comparator_loss":comparator_loss,
            "minimum_mean_loss":minimum_regret+comparator_loss,
            "minimum_mean_regret":minimum_regret,
            "lower":0.8*minimum_regret,
            "upper":5*(minimum_regret+comparator_loss)-comparator_loss,
        }
        ax.set_title(f"({chr(97+panel)}) {DATASET_LABELS.get(dataset,dataset)}",loc="left",fontsize=10)
        ax.set(xscale="log",yscale="log",xlim=(rates[0]/1.1,rates[-1]*1.1))
        ax.set_xlabel(r"initial learning rate $\eta_0$" if panel//2 == row_count-1 else "")
        ax.set_ylabel("final network regret" if panel%2 == 0 else "")
        style_axis(ax)
    axes[0,0].plot([],[],marker="o",linestyle="none",color="black",markersize=4.8,label="Post-hoc best")
    axes[0,0].legend(frameon=False,loc="upper left",ncol=2,
                     columnspacing=.8,handletextpad=.3,handlelength=1.8)
    fig.align_ylabels(axes[:,:])
    fig.canvas.draw()
    fig.savefig(FIGURES/"real_regret_full.pdf");fig.savefig(FIGURES/"real_regret_full.png",dpi=300)
    for ax,dataset in zip(axes.flat,datasets):
        limits=report["display"]["limits"][dataset]
        ax.set_ylim(limits["lower"],limits["upper"])
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,0].get_legend().remove()
    axes[-1,0].legend(handles,labels,frameon=False,loc="upper right",ncol=2,
                      columnspacing=.8,handletextpad=.3,handlelength=1.8)
    fig.canvas.draw()
    fig.savefig(FIGURES/"real_regret.pdf");fig.savefig(FIGURES/"real_regret.png",dpi=300);plt.close(fig)
    assert report["run_count"] == len(datasets)*seed_count*len(methods)*len(rates)
    (REAL_RESULTS/"sweep_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only",action="store_true",help="Update validated tables and reports without rebuilding plots.")
    args=parser.parse_args()
    FIGURES.mkdir(parents=True,exist_ok=True);TABLES.mkdir(parents=True,exist_ok=True)
    environment=json.loads((RESULTS/"environment.json").read_text())
    real_environment=json.loads((REAL_RESULTS/"environment.json").read_text())
    random_environment=json.loads((RANDOM_RESULTS/"environment.json").read_text())
    assert random_environment["fingerprint"] == CURRENT_RANDOM["fingerprint"]
    for inputs in (environment,real_environment,random_environment):
        for path,digest in inputs["input_sha256"].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest,path
    expected=[]
    for dataset in REAL_CONFIG["datasets"]:
        expected += [("real",dataset,label) for label in ("deco_exp","deco_kt","uncompressed","centralized","dogd","dc_dogd","choco_sgd")]
    for label in ("quant4","quant2","topk","randomk","sign","identity"):
        expected.append(("synthetic","heterogeneous",label))
        expected.append(("clipping","heterogeneous",label+"_unclipped"))
        if load_runs("synthetic","heterogeneous",label)[0]["alpha_bound"] < 1:
            expected.append(("synthetic","heterogeneous",label+"_safe"))
    expected += [("certified","heterogeneous",label) for label in ("linear","constant","matched_budget","gamma_half")]
    records=[]
    nonfinite_traces=[]
    for group,dataset,label in expected:
        for run in load_runs(group,dataset,label):
            trace=np.load(run_path(group,dataset,label,run["seed"]).with_suffix(".npz"))
            assert len(trace["round"]) == run["rounds"]
            assert int(trace["transmitted_bits"][-1]) == run["transmitted_bits"]
            assert np.array_equal(trace["round"],np.arange(1,run["rounds"]+1))
            nonfinite_fields={key:int(trace["round"][np.flatnonzero(~np.isfinite(trace[key]))[0]]) for key in trace.files if not np.isfinite(trace[key]).all()}
            if nonfinite_fields:
                nonfinite_traces.append({"group":group,"dataset":dataset,"label":label,"seed":run["seed"],"first_nonfinite_round_by_field":nonfinite_fields,"finite_final_regret":run["network_regret"] is not None})
            records.append(run)
            expected_fingerprint=real_environment["fingerprint"] if group == "real" else environment["fingerprint"]
            if group in ("synthetic","clipping") and label in ("randomk","randomk_safe","randomk_unclipped"):
                expected_fingerprint=random_environment["fingerprint"]
            assert run["fingerprint"] == expected_fingerprint,"mixed experiment versions"
    datasets=REAL_CONFIG["datasets"]
    methods=["linear","constant","matched_budget","gamma_half"]
    if not args.tables_only:
        apply_paper_style()
        from make_compression_diagnostic_assets import make_compression_diagnostic_figure
        make_compression_diagnostic_figure()
        row_count=math.ceil(len(datasets)/2)
        fig,axes=plt.subplots(row_count,2,figsize=(7.16,1.75*row_count),layout="constrained",squeeze=False)
        methods=["deco_exp","deco_kt","dogd","dc_dogd","choco_sgd"]
        for index,(ax,dataset) in enumerate(zip(axes.flat,datasets)):
            for method in methods:plot_curve(ax,"real",dataset,method,average=True)
            ax.set_title(f"({chr(97+index)}) {DATASET_LABELS.get(dataset,dataset)}",loc="left",fontsize=10)
            ax.set_xlabel("round" if index//2 == row_count-1 else "")
            ax.set_ylabel("network regret / round" if index%2 == 0 else "")
            ax.set_xlim(left=1)
            style_axis(ax)
        axes[0,0].legend(frameon=False,loc="upper right",ncol=2,
                         columnspacing=.8,handletextpad=.3,handlelength=1.8)
        fig.align_ylabels(axes[:,:])
        fig.savefig(FIGURES/"real_time_regret.pdf");fig.savefig(FIGURES/"real_time_regret.png",dpi=300);plt.close(fig)
        rate_sweep_figure(real_environment)
        fig,axes=plt.subplots(1,3,figsize=(7.16,1.8),layout="constrained")
        methods=["linear","constant","matched_budget","gamma_half"]
        for method in methods:
            plot_curve(axes[0],"certified","heterogeneous",method)
            plot_curve(axes[1],"certified","heterogeneous",method,average=True)
            plot_curve(axes[2],"certified","heterogeneous",method,xkey="transmitted_bits")
        axes[0].set(xlabel="round",ylabel="network regret")
        axes[1].set(xlabel="round",ylabel="network regret / round")
        axes[2].set(xlabel="broadcast payload (Mbit)",ylabel="network regret",xscale="log")
        for ax,title in zip(axes,("(a) Network regret","(b) Regret per round","(c) Communication cost")):
            ax.set_title(title,loc="left",fontsize=10)
            style_axis(ax)
        axes[1].legend(frameon=False,loc="upper right",handlelength=1.8)
        fig.align_ylabels(axes[:])
        fig.savefig(FIGURES/"certified_regret.pdf");fig.savefig(FIGURES/"certified_regret.png",dpi=300);plt.close(fig)
    lines=[r"\begin{tabular}{lrrrrr}",r"\toprule",r"Data & DECO-EF EXP & DECO-EF KT & DOGD & DC-DOGD & CHOCO online \\",r"\midrule"]
    for dataset in datasets:
        lines.append(dataset.replace("_",r"\_")+" & "+" & ".join(tex_result(load_runs("real",dataset,m)) for m in ("deco_exp","deco_kt","dogd","dc_dogd","choco_sgd"))+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (TABLES/"real_table.tex").write_text("\n".join(lines)+"\n")
    lines=[r"\begin{tabular}{lrrr}",r"\toprule",r"Schedule & Regret & Substeps & Mbit \\",r"\midrule"]
    for name in methods:
        runs=load_runs("certified","heterogeneous",name)
        lines.append(LABELS[name]+" & "+tex_result(runs)+f" & {runs[0]['gossip_substeps']:,} & {runs[0]['transmitted_bits']/1e6:.3f}"+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (TABLES/"certified_table.tex").write_text("\n".join(lines)+"\n")
    lines=[r"\begin{tabular}{lrrrr}",r"\toprule",r"Compressor & $\gamma_\star$ & Regret, $\gamma=1/2$ & Regret, $\gamma_\star$ & Mbit \\",r"\midrule"]
    aggregates=[]
    for name in ("quant4","quant2","topk","randomk","sign","identity"):
        runs=load_runs("synthetic","heterogeneous",name)
        safe=load_runs("synthetic","heterogeneous",name+"_safe") if runs[0]["alpha_bound"] < 1 else []
        safe_gamma=f"{safe[0]['gamma']:.5f}" if safe else "--"
        safe_regret=tex_result(safe) if safe else "not certified"
        lines.append(LABELS[name]+" & "+safe_gamma+" & "+tex_result(runs)+" & "+safe_regret+f" & {runs[0]['transmitted_bits']/1e6:.3f}"+r" \\")
        unclipped=load_runs("clipping","heterogeneous",name+"_unclipped")
        aggregates.append({"compressor":name,"alpha_bound":runs[0]["alpha_bound"],"gamma":.5,"gamma_safe":safe[0]["gamma"] if safe else None,"regret_mean_sd":mean_sd([r["network_regret"] for r in runs]),"safe_regret_mean_sd":mean_sd([r["network_regret"] for r in safe]),"clipped_queries":sum(r["clipped_queries"] for r in runs),"query_count":sum(r["query_count"] for r in runs),"max_query_correction":max(r["query_correction_max"] for r in runs),"clipped_seed_counts":[r["clipped_queries"] for r in runs],"unclipped_failures":sum(r["status"]!="complete" for r in unclipped),"unclipped_failure_rounds":{r["seed"]:r.get("first_nonfinite_round") for r in unclipped if r["status"]!="complete"},"finite_unclipped_regret_mean_sd":mean_sd([r["network_regret"] for r in unclipped]),"clipped_regret_range":[min(r["network_regret"] for r in runs),max(r["network_regret"] for r in runs)]})
    lines += [r"\bottomrule",r"\end{tabular}"]
    (TABLES/"compressor_table.tex").write_text("\n".join(lines)+"\n")
    report={"fingerprints":{"synthetic_certified":environment["fingerprint"],"real":real_environment["fingerprint"],"randomk":random_environment["fingerprint"]},"current_random_k":CURRENT_RANDOM["selected_k"],"displayed_run_count":len(records),"nonfinite_regret_count":sum(r["status"]!="complete" for r in records),"nonfinite_traces":nonfinite_traces,"diagnostic_only_overflow_count":sum(r["finite_final_regret"] for r in nonfinite_traces),"synthetic":aggregates,"certified":{},"real":{}}
    for method in methods:
        runs=load_runs("certified","heterogeneous",method)
        report["certified"][method]={"regret_mean_sd":mean_sd([r["network_regret"] for r in runs]),"total_bits":runs[0]["transmitted_bits"],"substeps":runs[0]["gossip_substeps"],"clipped_queries":sum(r["clipped_queries"] for r in runs)}
    for dataset in datasets:
        report["real"][dataset]={}
        for method in ("deco_exp","deco_kt","uncompressed","centralized","dogd","dc_dogd","choco_sgd"):
            runs=load_runs("real",dataset,method)
            report["real"][dataset][method]={"regret_mean_sd":mean_sd([r["network_regret"] for r in runs]),"rounds":runs[0]["rounds"],"total_bits":runs[0]["transmitted_bits"],"clipped_queries":sum(r["clipped_queries"] for r in runs)}
    (REAL_RESULTS/"paper_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
