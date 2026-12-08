import argparse
import csv
import json
import os
from pathlib import Path
import time

import pandas as pd
from PIL import Image

from common import ROOT, init_dirs, log_event, read_json, read_jsonl, root_path, write_json


FIGURES=("data_length_steps_dist","data_funnel","teacher_pass_by_difficulty","main_results_bar",
         "error_ratio_curve","learning_curve","accuracy_by_difficulty","error_type_breakdown","train_loss_curves")
REFERENCES=[
    ("Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems","https://arxiv.org/abs/2110.14168"),
    ("Wei et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models","https://arxiv.org/abs/2201.11903"),
    ("Zelikman et al. (2022). STaR","https://arxiv.org/abs/2203.14465"),
    ("Yuan et al. (2023). Scaling Relationship on Learning Mathematical Reasoning with Large Language Models","https://arxiv.org/abs/2308.01825"),
    ("Zhou et al. (2023). LIMA","https://arxiv.org/abs/2305.11206"),
    ("Chen et al. (2023). AlpaGasus","https://arxiv.org/abs/2307.08701"),
    ("GSM8K-Platinum","https://github.com/MadryLab/platinum-benchmarks"),
    ("Li et al. (2024). GSM-Plus","https://aclanthology.org/2024.acl-long.163/"),
    ("Patel et al. (2021). SVAMP","https://aclanthology.org/2021.naacl-main.168/"),
    ("Qwen Team. Qwen2.5 Technical Report","https://arxiv.org/abs/2412.15115"),
]


def markdown(header, rows):
    line=lambda values:"| "+" | ".join(map(str,values))+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*(line(row) for row in rows)])


def percentage(x):
    return f"{float(x):.2%}" if pd.notna(x) else "—"


def pp(x):
    return f"{x*100:+.2f} 个百分点"


def link(name,label=None):
    return f"[{label or name}](../outputs/tables/{name}.csv)"


def fig(name):
    return f"![{name}](../outputs/figures/{name}.png)"


def main(root,smoke):
    init_dirs(root)
    tab=root/"outputs/tables"
    data=root/"data"
    out=root/"outputs"
    frame=lambda name:pd.read_csv(tab/f"{name}.csv")
    configs=read_json(data/"processed/datasets.json")
    stats=frame("main_results")
    selection=frame("student_selection")
    quality=frame("quality_summary").set_index("metric").value.to_dict()
    data_stats=frame("dataset_stats")
    teacher=frame("quality_teacher_summary").iloc[0]
    training=frame("training_runs")
    pairs=frame("primary_comparisons")
    errors=frame("error_breakdown")
    noise=read_json(tab/"noise_design.json")
    env=read_json(ROOT/"outputs/environment.json")
    learning=read_json(out/"lr.json")["selected_lr"]
    student=read_json(out/"student.json")["student"]
    stat_manifest=read_json(out/"statistics_manifest.json")
    train_pool={x["id"] for x in read_jsonl(data/"splits/train_pool.jsonl")}
    val={x["id"] for x in read_jsonl(data/"splits/val.jsonl")}
    test={x["id"] for x in read_jsonl(data/"splits/test.jsonl")}
    assert not train_pool&val and not train_pool&test and not val&test
    if not smoke:
        assert (len(train_pool),len(val),len(test))==(6973,500,1319)
    pred_rows=read_jsonl(data/"teacher_samples/samples.jsonl")
    assert {r["id"] for r in pred_rows}==train_pool
    assert len(pred_rows)==len(train_pool)*(3 if smoke else 9)
    assert set(stats.config)=={"D0","TEACHER",*configs}
    assert len(stats)==len(stat_manifest["sets"])*len(set(stats.config))
    assert len(pairs)==3 and pairs.bootstrap_reps.ge(0).all()
    assert (out/"decisions.md").is_file()
    assert (out/"figures/FIGURE_INDEX.md").is_file()
    expected_train={(c,s) for c in configs for s in ([1] if smoke else [1,2,3])}
    assert expected_train<={(r.config,r.seed) for r in training.itertuples()}
    for name in FIGURES:
        with Image.open(out/"figures"/f"{name}.png") as image:
            assert image.width>=1280 and image.height>=720 and image.format=="PNG"
            image.verify()

    lookup=lambda c,s="test":stats.loc[stats.config.eq(c)&stats["set"].eq(s)].iloc[0]
    comparison_lines=[]
    for row in pairs.itertuples():
        if pd.isna(row.estimate):
            desc=row.status
        elif row.comparison=="N 曲线斜率":
            desc=f"每增加 10 个百分点错误率，准确率的线性变化为 {pp(row.estimate*.1)}，95% 区间 [{pp(row.ci_low*.1)}, {pp(row.ci_high*.1)}]。{row.status}。"
        else:
            desc=f"差值 {pp(row.estimate)}，95% 区间 [{pp(row.ci_low)}, {pp(row.ci_high)}]。{row.status}。"
        comparison_lines.append(f"- **{row.comparison}**。{desc}")
    stage_notes={"D0":"基座 8-shot","D1":"人工数据微调","D2":"验证后合成单解","D6":"验证后合成多解","TEACHER":"上限参考"}
    stage_rows=[]
    previous=None
    for key,label in stage_notes.items():
        result=lookup(key)
        gap=pp(result.accuracy_mean-previous) if previous is not None else "—"
        stage_rows.append((key,percentage(result.accuracy_mean),gap,label))
        previous=result.accuracy_mean

    matrix=[]
    for c in dict.fromkeys(stats.config):
        r=lookup(c)
        result=percentage(r.accuracy_mean)
        if pd.notna(r.accuracy_std):
            result+=f" ± {percentage(r.accuracy_std)}"
        matrix.append((c,result,percentage(r.format_fail_mean),f"{r.mean_output_tokens_mean:.1f}",percentage(r.uncontaminated_accuracy_mean)))
    step_rows=[]
    for key,rows in training.groupby("config",sort=False):
        if key not in configs:
            continue
        values=sorted(set(rows.optimizer_steps))
        step_rows.append((key,int(rows.train_rows.iloc[0])," / ".join(str(v) for v in values),
                          " / ".join(str(int(v)) for v in rows.sort_values("seed").train_truncated)))
    all_counts=", ".join(f"{s} {n:,}" for s,n in stat_manifest["sets"].items())
    numeric_note=""
    unscorable=data/"splits/gsm_plus_unscorable.json"
    if unscorable.is_file():
        review=read_json(unscorable)
        numeric_note=(f" GSM-Plus testmini 原版 {review['official_selected_rows']:,} 条，包含 "
                      f"{len(review['excluded']):,} 条无有限数值参考答案的题目。按统一的数值规则，其余 "
                      f"{review['scorable_rows']:,} 条可计分；原题和 ID 仍保存在数据导出。")

    optional_sets=[s for s in ("platinum","gsm_plus","svamp") if s in stat_manifest["sets"]]
    optional_rows=[(s,percentage(lookup("D0",s).accuracy_mean),percentage(lookup("D1",s).accuracy_mean),
                    percentage(lookup("D2",s).accuracy_mean),percentage(lookup("D6",s).accuracy_mean)) for s in optional_sets]
    exploration=[]
    for left,right in (("D2","D3"),("D6","D2")):
        exploration.append(f"{left} 相对 {right} 为 {pp(lookup(left).accuracy_mean-lookup(right).accuracy_mean)}")
    sizes=data_stats.set_index("config")
    curve=[(c,int(sizes.loc[c,"num_rows"]),percentage(lookup(c).accuracy_mean)) for c in ("D5_10","D5_25","D5_50","D2") if c in sizes.index]
    curve_gap=lookup("D2").accuracy_mean-lookup("D5_10").accuracy_mean
    curve_points=[lookup(c).accuracy_mean for c in ("D5_10","D5_25","D5_50","D2")]
    nondecreasing=all(a<=b for a,b in zip(curve_points,curve_points[1:]))
    ood_summary="；".join(
        f"{name} 上 D2 相对 D1 的变化为 {pp(lookup('D2',name).accuracy_mean-lookup('D1',name).accuracy_mean)}"
        for name in ("gsm_plus","svamp") if name in optional_sets
    )
    nc=[(r.config,percentage(r.error_rate),percentage(lookup(r.config).accuracy_mean)) for r in data_stats.itertuples()
        if r.config=="D2" or r.config.startswith("N_")]
    q=lambda k:str(quality.get(k,"不可用"))
    details=frame("error_transitions")
    err_rows=[(r.config,r.type,r.count) for r in errors.itertuples() if r.level=="automatic"]
    noise_detail=""
    if (tab/"noise_error_type_change.csv").is_file():
        effects=frame("noise_error_type_change")
        noise_detail="按全部主测试题计算，最高错误比例点相对 N_0 的各类变化为 "+"、".join(
            f"{row.type} {pp(row.noise_minus_verified)}" for row in effects.itertuples()
        )+"。这是描述性比较。"+link("noise_error_type_change")+"。"
    room=f"训练采用 {len(env['devices'])} 张 {env['devices'][0]['label']}，每卡一个任务。"
    smoke_title="（冒烟产物，仅用于验证工作流）" if smoke else ""
    text=[
        f"# 从数据到智能 · GSM8K 数据质量与小模型数学推理{smoke_title}",
        "",
        "## 1. 数据获取与理解",
        "",
        f"训练池 {len(train_pool):,} 题，验证集 {len(val):,} 题，主测试集 {len(test):,} 题。实际评估集和条数为 {all_counts}。原始题目、人工解答和标准数值答案使用稳定题目 ID 关联。{numeric_note}数据版本、许可证和缺失处理见 [数据说明](../data/README.md)。",
        "",
        "## 2. 数据质量分析",
        "",
        f"按小写和合并空白后的题干统计，训练来源内部、测试内部、训练来源与测试交叉的完全重复题对依次为 {q('q2_train_exact_pairs')}、{q('q2_test_exact_pairs')}、{q('q2_train_test_exact_pairs')}。词级 5-gram 与 MinHash 的近似重复题对依次为 {q('q2_train_near_pairs')}、{q('q2_test_near_pairs')}、{q('q2_train_test_near_pairs')}。词级 13-gram 重叠标记了 {q('q3_contaminated_test_questions')} 道主测试题，主结果保留全部题目。",
        f"人工计算标记中检测到 {q('q4_inconsistent_annotations')} 个可求值但不一致的表达式，涉及 {q('q4_inconsistent_rows')} 条解答。Platinum 对齐后的删除题数为 {q('q6_removed_questions')}，数值标签有变化的题数为 {q('q6_changed_numeric_labels')}。{link('quality_summary')}、{link('quality_contamination')}。",
        "",
        fig("data_length_steps_dist"),
        "",
        "## 3. 数据处理与样本构造",
        "",
        f"验证集与训练池的题目 ID 互斥。人工解答删除计算器标注，模型样本过滤截断和格式失败，再按题去重。答案验证是条件筛选，会改变进入 D2 的题目组成。D4 与 D2 等量，题目组成仍可能不同。D3 自然错误率为 {percentage(sizes.loc['D3','error_rate'])}。{link('dataset_stats')}。",
        f"错误比例曲线将题目集与正确部分绑定在 D2。错误解答只能从同时出现正确与错误样本的题目抽取，错误集中在相对难题，构成混杂。可行上限由 {percentage(noise['r_max_initial'])} 变为 {percentage(noise['r_max_final'])}，最终保留比例见 [构造记录](../outputs/tables/noise_design.json)。",
        "",
        fig("data_funnel"),
        "",
        "## 4. 数据分析",
        "",
        f"教师在训练池的贪心准确率为 {percentage(teacher.greedy_accuracy)}，pass@{int(teacher.k)} 为 {percentage(teacher.pass_at_k)}。按参考解答中计算器标记数分组可观察生成质量与任务复杂度的关系。零标记题保留在总体评估和步数分布，五个指定难度桶只统计至少一个标记的题。末值相同的生成解答仍可能包含过程错误。{link('quality_teacher_difficulty')}、{link('quality_teacher_status')}。",
        "",
        fig("teacher_pass_by_difficulty"),
        "",
        "## 5. 基线方法",
        "",
        f"两个基座候选用同一批八个训练池示例在验证集比较。候选成绩为 "+ "、".join(f"{row.candidate} {percentage(row.validation_accuracy)}" for row in selection.itertuples())+
        f"，按预设阈值冻结 {student}。D0 在主测试集的准确率为 {percentage(lookup('D0').accuracy_mean)}。教师参考在主测试集为 {percentage(lookup('TEACHER').accuracy_mean)}，它的提示格式和模型规模不同。{link('student_selection')}。",
        "",
        "## 6. 模型设计与训练",
        "",
        f"学习率按两次完整训练的验证准确率冻结为 `{learning:g}`。最终微调设置为全参数 BF16、有效批量 64，梯度检查点，最大序列 768，训练三轮。提示部分屏蔽损失。每轮的验证损失用于监控，评估使用训练结束的模型。{room}不同数据量导致不同优化步数。{link('learning_rate_selection')}、{link('training_runs')}。",
        "",
        markdown(["配置","每种子训练条数","各次实际步数（相同值合并）","逐种子截断条数"],step_rows),
        "",
        fig("train_loss_curves"),
        "",
        "## 7. 结果与评价",
        "",
        "以数值误差小于 1e-4 为判对标准。无可解析数字计错。SFT 指标按种子均值和样本标准差报告，D0 与教师只有一次固定解码。去掉 13-gram 重叠题单列用于稳健性检查。",
        "",
        markdown(["配置","主测试准确率","格式失败率","平均输出 token","去掉重叠题"],matrix),
        "",
        fig("main_results_bar"),
        "",
        fig("accuracy_by_difficulty"),
        "",
        "## 8. 对比实验",
        "",
        "三个主要比较按题配对重抽样，先对同一题的各训练种子取均值。置信区间包含 0 时，没有观察到可靠差异。学习曲线、D3/D6 和辅助数据集对比为探索性结果。",
        "",
        *comparison_lines,
        "",
        f"等量验证过滤以 D2 对 D4 的区间为依据，等量抽样并不消除题目选择差异。其他探索对比中，{'，'.join(exploration)}。D6 同时增加解法数、训练行数和训练步数，无法单独归因于解法多样性。{link('primary_comparisons')}。",
        "",
        "错误比例曲线的横轴为实际错误率。斜率依赖固定题目集上可实现的扰动范围。",
        "",
        markdown(["配置","实际错误率","主测试准确率"],nc),
        "",
        fig("error_ratio_curve"),
        "",
        f"学习曲线按嵌套的已验证合成数据子集展示。从 10% 到全量，主测试准确率变化 {pp(curve_gap)}，各点{'单调不降' if nondecreasing else '有回落'}。各点固定训练三轮，数据量变化伴随优化步数变化。",
        "",
        markdown(["配置","训练行数","主测试准确率"],curve),
        "",
        fig("learning_curve"),
        "",
        f"分布外泛化按数据集单列。{ood_summary or '本次没有可用的分布外评估集'}。这些是探索性差值。GSM-Plus 的题目经 GSM8K 变换，Platinum 是原测试来源的修订辅助集。",
        "",
        markdown(["评估集","D0","D1","D2","D6"],optional_rows),
        "",
        "## 9. 错误案例分析",
        "",
        "先按格式失败、截断、显式算术错误、其余推理错误依次分类。推理细分由教师自动标注，待人工核验。按主测试集全部题目作分母比较 N_0 与可行的最大错误比例点。细分结果不能用来推断模型内部的失误机制。",
        "",
        markdown(["配置","自动错误类型","题数"],err_rows),
        "",
        noise_detail,
        "",
        "在 seed 1 的转移中，"+"、".join(f"{r.transition} {r.count} 题" for r in details.itertuples())+
        f"。例子与逐类统计见 [错例](../outputs/tables/error_examples.md) 、{link('error_breakdown')}和{link('manual_check')}。",
        "",
        fig("error_type_breakdown"),
        "",
        "## 10. 从数据到智能过程分析",
        "",
        markdown(["阶段","GSM8K test 准确率","相对上一阶段的变化","说明"],stage_rows),
        "",
        "原始数据、生成与验证流程优先提供可追溯的样本筛选与公平比较。关于验证过滤、错误比例和人工与合成来源的结论，以第 8 节三项主要比较为准。绝对分数受提示、标签质量、任务分布和预训练暴露共同影响。",
        "",
        "局限包括三种训练随机种子、单一冻结学生模型、错误样本集中于更难题目的混杂、教师可能见过 GSM8K 类数据，以及教师裁判分类未经人工核验。",
        "",
        "## 参考文献",
        "",
        *[f"- [{title}]({url})" for title,url in REFERENCES],
        "",
        "## AI 工具使用声明",
        "",
        "（由用户补充。）",
        "",
    ]
    (root/"report/REPORT.md").write_text("\n".join(text),encoding="utf-8")
    slides=[
        ("研究问题","主结果表","说明来源、质量和数量这三个变量。"),
        ("原始数据与质检","data_length_steps_dist.png",f"展示训练池 {len(train_pool):,} 题、固定验证与测试边界，以及两类重复检查。"),
        ("教师生成与过滤","data_funnel.png",f"说明贪心准确率 {percentage(teacher.greedy_accuracy)} 和 pass@{int(teacher.k)} {percentage(teacher.pass_at_k)}。"),
        ("训练组如何构造","dataset_stats.csv","区分单解、验证、等量对照、嵌套数据量和固定题目的错误干预。"),
        ("基座与微调","main_results_bar.png",f"说明选定的学生 {student}、三种子评估与验证集使用方式。"),
        ("验证过滤与数据来源","primary_comparisons.csv",comparison_lines[0]+" "+comparison_lines[-1]),
        ("数据质量剂量效应","error_ratio_curve.png",comparison_lines[1]+" 说明错误集中于较难的题目。"),
        ("数据量与泛化","learning_curve.png","比较小样本和全量点。强调固定 epoch 增加了优化步数，并分开介绍辅助集。"),
        ("错误类型与逐题转移","error_type_breakdown.png","解读格式、算术与推理错误。教师分类需要人工核验。"),
        ("结论与局限","第 10 节阶段表","概括有置信区间支持的结论，并指出种子、学生规模、预训练暴露和裁判限制。"),
    ]
    deck=["# 五分钟 PPT 大纲",""]
    for i,(title,visual,speech) in enumerate(slides,1):
        deck.extend([f"## {i}. {title}（约 30 秒）","",f"图表 · {visual}","",f"讲稿要点 · {speech}",""])
    (root/"report/ppt_outline.md").write_text("\n".join(deck),encoding="utf-8")
    write_json(out/"final_receipt.json",{"mode":"smoke" if smoke else "full","configs":list(configs),
               "evaluation_sets":stat_manifest["sets"],"training_runs":len(expected_train),
               "report":"report/REPORT.md","ppt":"report/ppt_outline.md","figures":len(FIGURES),
               "primary_comparisons":pairs.fillna("").to_dict("records")})
    log_event(root,"报告、讲稿、预测覆盖、训练种子、九图与主要统计已核查。")


def summary(root):
    begin=int((ROOT/"outputs/state/wallclock_start_epoch").read_text())
    print(f"总耗时（自首个环境准备作业实际启动） {time.time()-begin:.0f} 秒")
    for name in ("main_results","primary_comparisons"):
        print("\n"+(root/"outputs/tables"/f"{name}.csv").read_text())
    print("产物文件清单")
    for pattern in ("outputs/tables/*","outputs/figures/*","outputs/preds/*","report/*"):
        for name in sorted(root.glob(pattern)):
            if name.is_file():
                print(name.relative_to(root))
    print("用户人工事项：manual_check.csv 标注、AI 工具使用声明、docx/PPT/视频制作")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--terminal-summary",action="store_true")
    args=parser.parse_args()
    if args.terminal_summary:
        summary(root_path(args.smoke))
    else:
        main(root_path(args.smoke),args.smoke)

