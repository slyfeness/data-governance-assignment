import argparse
import csv
from pathlib import Path

import numpy as np

from common import SETS, STEP_GROUPS, init_dirs, is_correct, log_event, read_json, read_jsonl, root_path, step_group, write_json


def table(root,name,rows,fields=None):
    path=root/"outputs/tables"/f"{name}.csv"
    rows=list(rows)
    fields=fields or list(rows[0])
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pred_file(root,config,seed,name):
    return root/"outputs/preds"/f"{config}_s{seed}_{name}.jsonl"


def read_aligned(root,config,seed,name,rows):
    file=pred_file(root,config,seed,name)
    preds=read_jsonl(file)
    lookup={p["id"]:p for p in preds}
    if len(lookup)!=len(preds) or set(lookup)!={row["id"] for row in rows}:
        raise ValueError(f"Prediction coverage differs from its dataset: {file}")
    aligned=[lookup[row["id"]] for row in rows]
    for row,pred in zip(rows,aligned):
        assert pred["gt"]==row["gt"],(file,row["id"])
        assert bool(pred["correct"])==is_correct(pred["pred"],row["gt"]),(file,row["id"])
        assert bool(pred["format_fail"])==(pred["pred"] is None),(file,row["id"])
    return aligned


def interval(effect,n=10000):
    rng=np.random.default_rng(0)
    chunks=[]
    for start in range(0,n,250):
        ids=rng.integers(0,len(effect),size=(min(250,n-start),len(effect)))
        chunks.append(effect[ids].mean(axis=1))
    return np.quantile(np.concatenate(chunks),[.025,.975]).tolist()


def group_compare(name,effects,scale,smoke):
    if effects is None:
        return {"comparison":name,"estimate":"","ci_low":"","ci_high":"","seed_1":"","seed_2":"",
                "seed_3":"","bootstrap_reps":0,"status":"没有可行的非零错误比例，斜率不可估计","unit":scale}
    per_question=effects.mean(axis=0)
    low,high=interval(per_question,500 if smoke else 10000)
    return {"comparison":name,"estimate":float(per_question.mean()),"ci_low":low,"ci_high":high,
            **{f"seed_{s}":float(effects[s-1].mean()) if s<=len(effects) else "" for s in (1,2,3)},
            "bootstrap_reps":500 if smoke else 10000,
            "status":"没有观察到可靠差异" if low<=0<=high else ("正向" if low>0 else "负向"),"unit":scale}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root=root_path(args.smoke)
    init_dirs(root)
    configs=read_json(root/"data/processed/datasets.json")
    sets={s:read_jsonl(root/"data/splits"/f"{s}.jsonl") for s in SETS if (root/"data/splits"/f"{s}.jsonl").is_file()}
    assert "test" in sets and "val" in sets
    polluted_file=root/"outputs/tables/quality_contaminated_ids.json"
    polluted=set(read_json(polluted_file))
    configs_seeds={"D0":[0],"TEACHER":[0],**{config:([1] if args.smoke else [1,2,3]) for config in configs}}
    detail=[]
    summaries=[]
    by_difficulty=[]
    test_matrix={}
    for config,seeds in configs_seeds.items():
        for name,rows in sets.items():
            seed_preds=[read_aligned(root,config,seed,name,rows) for seed in seeds]
            matrix=np.array([[p["correct"] for p in preds] for preds in seed_preds],dtype=float)
            if name=="test":
                test_matrix[config]=matrix
            metrics=[]
            for i,seed in enumerate(seeds):
                p=seed_preds[i]
                clean=[j for j,row in enumerate(rows) if row["id"] not in polluted]
                metric={"config":config,"seed":seed,"set":name,"rows":len(rows),"accuracy":float(matrix[i].mean()),
                        "format_fail":float(np.mean([x["format_fail"] for x in p])),
                        "mean_output_tokens":float(np.mean([x["n_tokens"] for x in p])),
                        "truncated_rate":float(np.mean([x["truncated"] for x in p])),
                        "uncontaminated_rows":len(clean) if name=="test" else "",
                        "uncontaminated_accuracy":float(matrix[i,clean].mean()) if name=="test" and clean else ""}
                detail.append(metric)
                metrics.append(metric)
                if name=="test":
                    for group in STEP_GROUPS:
                        idx=[j for j,row in enumerate(rows) if step_group(row["steps"])==group]
                        by_difficulty.append({"config":config,"seed":seed,"step_group":group,"rows":len(idx),
                                              "accuracy":float(matrix[i,idx].mean()) if idx else ""})
            summary={"config":config,"set":name,"rows":len(rows),"seeds":len(seeds)}
            for key in ("accuracy","format_fail","mean_output_tokens","truncated_rate","uncontaminated_accuracy"):
                values=[m[key] for m in metrics if m[key]!=""]
                summary[f"{key}_mean"]=float(np.mean(values)) if values else ""
                summary[f"{key}_std"]=float(np.std(values,ddof=1)) if len(values)>1 else ""
                if key=="accuracy":
                    for seed in (0,1,2,3):
                        summary[f"accuracy_s{seed}"]=next((m[key] for m in metrics if m["seed"]==seed),"")
            summaries.append(summary)

    x=[(0.0,"D2"),*sorted((float(c[2:]),c) for c in configs if c.startswith("N_"))]
    slopes=None
    if len(x)>1:
        actual={r["config"]:float(r["error_rate"]) for r in csv.DictReader((root/"outputs/tables/dataset_stats.csv").open())}
        rates=np.array([actual[c] for _,c in x])
        centered=rates-rates.mean()
        if not np.any(centered):
            raise ValueError("Error proportions do not differ")
        slopes=np.tensordot(centered/(centered@centered),np.stack([test_matrix[c] for _,c in x]),axes=(0,0))
    comparisons=[group_compare("D2 vs D4",test_matrix["D2"]-test_matrix["D4"],"accuracy",args.smoke),
                 group_compare("N 曲线斜率",slopes,"accuracy per unit increase in error fraction",args.smoke),
                 group_compare("D2 vs D1",test_matrix["D2"]-test_matrix["D1"],"accuracy",args.smoke)]
    table(root,"main_results",summaries)
    table(root,"per_seed_results",detail)
    table(root,"accuracy_by_difficulty",by_difficulty)
    table(root,"primary_comparisons",comparisons)
    write_json(root/"outputs/statistics_manifest.json",{"configs":configs_seeds,"sets":{k:len(v) for k,v in sets.items()},
               "primary_comparisons":comparisons,"bootstrap_seed":0})
    log_event(root,f"统计完成。{len(summaries)} 个配置×评估集结果；题级配对 bootstrap，三种子先在题内平均。")


if __name__=="__main__":
    main()

