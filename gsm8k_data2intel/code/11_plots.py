import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import STEP_GROUPS, init_dirs, log_event, read_json, root_path

ACC_LABEL="Accuracy (%)"


def main(smoke):
    root=root_path(smoke)
    init_dirs(root)
    tables=root/"outputs/tables"
    figures=root/"outputs/figures"
    stats=pd.read_csv(tables/"main_results.csv")
    detail=pd.read_csv(tables/"per_seed_results.csv")
    ds=pd.read_csv(tables/"dataset_stats.csv")
    group=pd.read_csv(tables/"accuracy_by_difficulty.csv")
    index={}

    def finish(fig,name,*files):
        fig.tight_layout()
        fig.savefig(figures/f"{name}.png",dpi=200)
        plt.close(fig)
        index[name]=files

    lengths=pd.read_csv(tables/"quality_lengths.csv")
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    train=lengths[lengths["set"].isin(["train","train_pool"])]
    if train.empty:
        train=lengths
    for ax,key,title in zip(axes,["question_tokens","solution_tokens","steps"],["Question tokens","Solution tokens","Calculator steps"]):
        ax.hist(train[key].dropna(),bins=30 if key.endswith("_tokens") else np.arange(0,train[key].max()+2)-.5,
                color="#296a83",edgecolor="white")
        ax.set(xlabel=title,ylabel="Training questions")
    finish(fig,"data_length_steps_dist","tables/quality_lengths.csv")

    funnel=pd.read_csv(tables/"data_funnel.csv")
    f_labels={"train_pool_questions":"Training questions","generated_samples":"Generated samples",
              "valid_samples":"Valid samples","correct_samples":"Correct samples",
              "dedup_correct_samples":"Distinct correct samples","d2_rows":"D2 training rows"}
    fig,ax=plt.subplots(figsize=(8,4))
    bars=ax.barh([f_labels.get(x,x.replace("_"," ")) for x in funnel.stage],funnel["count"],color="#316d86")
    ax.invert_yaxis()
    ax.bar_label(bars,labels=[f"{x:,}" for x in funnel["count"]],padding=3)
    ax.margins(x=.17)
    ax.set_xlabel("Items at stage")
    finish(fig,"data_funnel","tables/data_funnel.csv")

    difficult=pd.read_csv(tables/"quality_teacher_difficulty.csv")
    per_question=pd.read_csv(tables/"quality_teacher_correct_count.csv")
    difficulty={str(k).replace("-","–"):i for i,k in enumerate(STEP_GROUPS)}
    order=sorted(range(len(difficult)),key=lambda i:difficulty.get(str(difficult.iloc[i].step_group).replace("-","–"),10))
    difficult=difficult.iloc[order]
    pass_col=next(k for k in difficult if k.startswith("pass_at"))
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].plot(difficult.step_group,difficult.greedy_accuracy*100,"o-",label="Greedy")
    axes[0].plot(difficult.step_group,difficult[pass_col]*100,"s--",label=f"Pass@{2 if smoke else 8}")
    axes[0].set(xlabel="Reference steps",ylabel=ACC_LABEL,ylim=(0,103))
    axes[0].legend()
    axes[1].bar(per_question.correct_samples,per_question.questions,color="#316d86")
    axes[1].set(xlabel="Correct attempts per question",ylabel="Questions")
    finish(fig,"teacher_pass_by_difficulty","tables/quality_teacher_difficulty.csv","tables/quality_teacher_correct_count.csv")

    def lookup(config,set_name="test"):
        return stats.loc[stats.config.eq(config)&stats["set"].eq(set_name)].iloc[0]

    main_configs=[c for c in ("D0","D1","D2","D3","D4","D5_10","D5_25","D5_50","D6") if c in set(stats.config)]
    fig,ax=plt.subplots(figsize=(8,4))
    bars=[lookup(c) for c in main_configs]
    ax.bar(main_configs,[p.accuracy_mean*100 for p in bars],yerr=[100*p.accuracy_std if pd.notna(p.accuracy_std) else 0 for p in bars],
           color="#317894",capsize=3)
    for i,c in enumerate(main_configs):
        points=detail.loc[detail.config.eq(c)&detail["set"].eq("test"),"accuracy"].to_numpy()*100
        ax.scatter(i+np.linspace(-.10,.10,len(points)),points,color="#c25824",s=17,zorder=5)
    ax.axhline(lookup("TEACHER").accuracy_mean*100,ls="--",color="#404651",label="Teacher reference")
    ax.set(ylabel=ACC_LABEL,ylim=(0,104))
    ax.legend()
    finish(fig,"main_results_bar","tables/main_results.csv","tables/per_seed_results.csv")

    fig,ax=plt.subplots(figsize=(8,4))
    noise=ds.loc[ds.config.eq("D2")|ds.config.str.startswith("N_")].sort_values("error_rate")
    for name,p in stats.groupby("set",sort=False):
        if name=="val":
            continue
        y=[lookup(c,name).accuracy_mean*100 for c in noise.config]
        style={"lw":2.5,"alpha":1} if name=="test" else {"lw":1,"alpha":.75}
        ax.plot(noise.error_rate*100,y,"o-",label="GSM8K" if name=="test" else name,**style)
    ax.set(xlabel="Actual incorrect solution fraction (%)",ylabel=ACC_LABEL,ylim=(0,104))
    ax.legend()
    finish(fig,"error_ratio_curve","tables/dataset_stats.csv","tables/main_results.csv")

    fig,ax=plt.subplots(figsize=(8,4))
    configured=[(10,"D5_10"),(25,"D5_25"),(50,"D5_50"),(100,"D2")]
    configured=[(x,c) for x,c in configured if c in set(stats.config)]
    values=[lookup(c) for _,c in configured]
    ax.errorbar([x for x,_ in configured],[m.accuracy_mean*100 for m in values],
                yerr=[m.accuracy_std*100 if pd.notna(m.accuracy_std) else 0 for m in values],
                fmt="o-",capsize=3,color="#296a83",label="Verified synthetic")
    for c,cl in [("D1","#b95927"),("D0","#383c46")]:
        ax.axhline(lookup(c).accuracy_mean*100,ls="--",color=cl,label=c)
    ax.set(xlabel="Fraction of D2 rows (%)",ylabel=ACC_LABEL,ylim=(0,104))
    ax.legend()
    finish(fig,"learning_curve","tables/main_results.csv","tables/dataset_stats.csv")

    fig,ax=plt.subplots(figsize=(8,4))
    for c in ("D0","D1","D2","D6"):
        if c not in set(group.config):
            continue
        avg=group[group.config.eq(c)].groupby("step_group").accuracy.mean()
        vals=[avg.get(bucket,np.nan)*100 for bucket in STEP_GROUPS]
        ax.plot([s.replace("–","-") for s in STEP_GROUPS],vals,"o-",label=c)
    ax.set(xlabel="Reference steps",ylabel=ACC_LABEL,ylim=(0,104))
    ax.legend()
    finish(fig,"accuracy_by_difficulty","tables/accuracy_by_difficulty.csv")

    errors=pd.read_csv(tables/"error_breakdown.csv")
    matrix=errors.loc[errors.level.eq("automatic")].pivot(index="config",columns="type",values="count")
    order=list(dict.fromkeys(errors.config))
    matrix=matrix.reindex(order)
    fig,ax=plt.subplots(figsize=(8,4))
    bottom=np.zeros(len(matrix))
    for name,color in zip(("format_fail","truncated","arithmetic_error","reasoning_error"),
                          ("#516b8b","#d18e37","#af5f5a","#39816d")):
        vals=matrix[name].to_numpy()
        ax.bar(matrix.index,vals,bottom=bottom,label=name.replace("_"," "),color=color)
        bottom+=vals
    ax.set_ylabel("Incorrect questions")
    ax.legend()
    finish(fig,"error_type_breakdown","tables/error_breakdown.csv")

    fig,ax=plt.subplots(figsize=(10,5))
    sources=[]
    for c in sorted(set(stats.config)-{"D0","TEACHER"}):
        file=root/"outputs/logs/csv"/f"{c}_s1.csv"
        loss=pd.read_csv(file)
        loss=loss[loss.loss.notna()]
        ax.plot(loss.step,loss.loss,label=c,alpha=.85)
        sources.append(f"logs/csv/{file.name}")
    ax.set(xlabel="Optimizer step (seed 1)",ylabel="Training loss")
    ax.legend(ncol=3,fontsize=8)
    finish(fig,"train_loss_curves",*sources)

    text=["# 图表索引","","PNG 以 200 dpi 导出。每图的输入如下。",""]
    for name,files in index.items():
        text.append(f"- [{name}.png]({name}.png) · "+", ".join(f"[{f}](../{f})" for f in files))
    (figures/"FIGURE_INDEX.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    log_event(root,f"生成 {len(index)} 张图和索引。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    main(args.smoke)

