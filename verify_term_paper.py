# -*- coding: utf-8 -*-
"""
自然语言处理期末大作业 —— 离线秒级可复现独立核验脚本
运行方式：python verify_term_paper.py
依赖：仅需 numpy（若未安装 pandas，自动回退至 Python 标准库 csv 读取，普通 CPU 数秒内完成）
功能：直接基于仓库留存的 5 折折外与测试集概率缓存（.npz / .csv），独立重算并核验：
  [1] 6 组 5 折骨干模型的 OOF 与官方测试集 Acc / Macro-F1（表 5）
  [2] 4 骨干 OOF 加权集成与 9->3 树归并方式消融（硬映射 / 概率软归并 / 仅粗头 / 双头耦合，表 5 & 4.3 节）
  [3] 严格按 OOF 选模的系统（集成 + 类别乘子）与最终系统（集成 + I-LRSL + 类别乘子）（表 5 & 表 8）
  [4] 统计显著性检验（精确双侧 McNemar + 10,000 次配对 Bootstrap，表 9）
  [5] 开源指令大模型 Qwen2.5-3B-Instruct 对照（Zero-shot / 3-shot，表 5）
  [6] QNLI 跨场景迁移基线与多比例数据效率曲线（表 6）
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None


def read_pred_csv(path: Path, cols: list[str]) -> dict[str, np.ndarray]:
    """优先用 pandas 快速读取；若环境未装 pandas，自动回退到标准库 csv，确保纯 numpy 环境零报错运行。"""
    if pd is not None:
        df = pd.read_csv(path)
        return {c: df[c].values for c in cols}
    out = {c: [] for c in cols}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for c in cols:
                out[c].append(float(row[c]))
    return {c: np.array(v, dtype=np.float64) for c, v in out.items()}

ROOT = Path(__file__).resolve().parent
LAB_PRED_DIR = ROOT / "outputs" / "predictions"
CLOUD_DIR = ROOT / "outputs_term_paper"
CLARITY_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]

# 9 类细粒度回避策略 -> 3 类清晰度确定性映射矩阵 M (9 x 3)
# 细类顺序与 data_hierarchical.py 一致：
# 0:Explicit -> 0(CR); 1:Implicit,2:Dodging,3:General,4:Deflection,5:Partial -> 1(Amb);
# 6:Declining,7:Claims ignorance,8:Clarification -> 2(CNR)
FINE_TO_COARSE = np.array([0, 1, 1, 1, 1, 1, 2, 2, 2], dtype=int)
TREE_M = np.zeros((9, 3), dtype=np.float64)
for _j, _c in enumerate(FINE_TO_COARSE):
    TREE_M[_j, _c] = 1.0


def eval_clf(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> dict:
    acc = float(np.mean(y_true == y_pred))
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "per_class_f1": f1s}


def exact_mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple:
    """精确双侧 McNemar 检验（不依赖 scipy）：返回 (a胜b负 b01, a负b胜 b10, 精确双侧 p)"""
    ca = (pred_a == y_true)
    cb = (pred_b == y_true)
    win_a = int(np.sum(ca & (~cb)))
    win_b = int(np.sum((~ca) & cb))
    n = win_a + win_b
    if n == 0:
        return win_a, win_b, 1.0
    k = min(win_a, win_b)
    # exact two-sided binomial p(X <= k) * 2 under Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return win_a, win_b, float(min(1.0, 2.0 * tail))


def paired_bootstrap_f1(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                        n_boot: int = 10000, seed: int = 42) -> tuple:
    """配对 Bootstrap 双侧检验（10,000 次，向量化计算）"""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs = eval_clf(y_true, pred_a)["macro_f1"] - eval_clf(y_true, pred_b)["macro_f1"]
    idx = np.array([rng.integers(0, n, size=n) for _ in range(n_boot)])
    yt = y_true[idx]
    pa = pred_a[idx]
    pb = pred_b[idx]

    def _batch_macro_f1(y_b, p_b):
        f1_sum = np.zeros(n_boot, dtype=np.float64)
        for c in range(3):
            tp = np.sum((y_b == c) & (p_b == c), axis=1)
            fp = np.sum((y_b != c) & (p_b == c), axis=1)
            fn = np.sum((y_b == c) & (p_b != c), axis=1)
            denom = 2 * tp + fp + fn
            f1_sum += np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
        return f1_sum / 3.0

    diffs = _batch_macro_f1(yt, pa) - _batch_macro_f1(yt, pb)
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_two = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    return float(obs), ci_lo, ci_hi, p_two


def main():
    print("=" * 78)
    print("  自然语言处理期末大作业：全链路核心指标与显著性离线独立复算核验")
    print("=" * 78)

    master = json.loads((CLOUD_DIR / "final_eval" / "term_paper_master_results.json").read_text(encoding="utf-8"))
    deep = json.loads((CLOUD_DIR / "final_eval" / "deep_supplement_analysis.json").read_text(encoding="utf-8"))
    qnli_json = json.loads((CLOUD_DIR / "qnli_efficiency" / "qnli_efficiency_summary.json").read_text(encoding="utf-8"))
    llm_json = json.loads((CLOUD_DIR / "llm_baseline" / "llm_baseline_summary.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # [1] 6 组 5 折骨干模型：从 summary_bundle.npz 独立重算 OOF 与测试集
    # ------------------------------------------------------------------
    print("\n[1] 6 组 5 折骨干模型 OOF / 测试集独立重算（来源：summary_bundle.npz）：")
    bundles = {}
    for exp in [
        "deberta_v3_base_320_single",
        "deberta_v3_base_512_single",
        "deberta_v3_base_hier512",
        "roberta_large_hier512",
        "electra_large_hier512",
        "deberta_v3_large_hier512",
    ]:
        b = np.load(CLOUD_DIR / "kfold" / exp / "summary_bundle.npz")
        bundles[exp] = b
        y_oof, y_te = b["y_oof"].astype(int), b["y_test"].astype(int)
        p_oof = b["oof_p_coupled"] if "oof_p_coupled" in b else b["oof_p3"]
        p_te = b["test_p_coupled"] if "test_p_coupled" in b else b["test_p3"]
        m_oof = eval_clf(y_oof, np.argmax(p_oof, axis=1))
        m_te = eval_clf(y_te, np.argmax(p_te, axis=1))

        md = json.loads((CLOUD_DIR / "kfold" / exp / "metrics.json").read_text(encoding="utf-8"))
        rep_oof = md.get("oof_metrics_coupled", md["oof_metrics_head3"])
        rep_te = md.get("test_metrics_coupled", md["test_metrics_head3"])
        err = max(abs(m_oof["macro_f1"] - rep_oof["macro_f1"]), abs(m_te["macro_f1"] - rep_te["macro_f1"]))
        assert err < 1e-4, f"{exp} 复算偏差过大: {err}"
        print(f"    {exp:28s} | OOF F1={m_oof['macro_f1']:.4f} | Test Acc={m_te['accuracy']:.4f} F1={m_te['macro_f1']:.4f} (diff={err:.6f})")

    # ------------------------------------------------------------------
    # [2] 4 骨干 OOF 加权集成与 9->3 层级归并方式消融（独立重算）
    # ------------------------------------------------------------------
    print("\n[2] 4 骨干 OOF 加权集成与 9->3 层级归并消融（权重 [0.35, 0.00, 0.30, 0.35]）：")
    ens_models = ["deberta_v3_base_hier512", "roberta_large_hier512", "electra_large_hier512", "deberta_v3_large_hier512"]
    weights = np.array([0.35, 0.00, 0.30, 0.35], dtype=np.float64)
    y_oof = bundles[ens_models[0]]["y_oof"].astype(int)
    y_te = bundles[ens_models[0]]["y_test"].astype(int)

    oof_p3 = sum(w * bundles[m]["oof_p3"] for w, m in zip(weights, ens_models))
    te_p3 = sum(w * bundles[m]["test_p3"] for w, m in zip(weights, ens_models))
    oof_p9 = sum(w * bundles[m]["oof_p9"] for w, m in zip(weights, ens_models))
    te_p9 = sum(w * bundles[m]["test_p9"] for w, m in zip(weights, ens_models))
    oof_coupled = sum(w * bundles[m]["oof_p_coupled"] for w, m in zip(weights, ens_models))
    te_coupled = sum(w * bundles[m]["test_p_coupled"] for w, m in zip(weights, ens_models))

    # 硬映射 argmax vs 树矩阵软归并 vs 仅粗头 vs 双头耦合
    pred_oof_hard = FINE_TO_COARSE[np.argmax(oof_p9, axis=1)]
    pred_te_hard = FINE_TO_COARSE[np.argmax(te_p9, axis=1)]
    pred_oof_soft = np.argmax(oof_p9 @ TREE_M, axis=1)
    pred_te_soft = np.argmax(te_p9 @ TREE_M, axis=1)
    pred_oof_head3 = np.argmax(oof_p3, axis=1)
    pred_te_head3 = np.argmax(te_p3, axis=1)
    pred_oof_ens = np.argmax(oof_coupled, axis=1)
    pred_te_ens = np.argmax(te_coupled, axis=1)

    m_hard_te = eval_clf(y_te, pred_te_hard)
    m_soft_te = eval_clf(y_te, pred_te_soft)
    m_h3_te = eval_clf(y_te, pred_te_head3)
    m_ens_oof = eval_clf(y_oof, pred_oof_ens)
    m_ens_te = eval_clf(y_te, pred_te_ens)
    print(f"    9->3 硬映射 argmax     | OOF F1={eval_clf(y_oof, pred_oof_hard)['macro_f1']:.4f} | Test F1={m_hard_te['macro_f1']:.4f}")
    print(f"    9->3 树矩阵软归并 p9*M | OOF F1={eval_clf(y_oof, pred_oof_soft)['macro_f1']:.4f} | Test F1={m_soft_te['macro_f1']:.4f}")
    print(f"    仅粗类头 p3            | OOF F1={eval_clf(y_oof, pred_oof_head3)['macro_f1']:.4f} | Test F1={m_h3_te['macro_f1']:.4f}")
    print(f"    OOF 加权集成(双头耦合) | OOF F1={m_ens_oof['macro_f1']:.4f} | Test Acc={m_ens_te['accuracy']:.4f} F1={m_ens_te['macro_f1']:.4f}")
    assert abs(m_ens_te["macro_f1"] - master["ensemble_variants"]["WeightedBlend"]["test"]["macro_f1"]) < 1e-4

    # ------------------------------------------------------------------
    # [3] 严格 OOF 选模系统 vs 最终系统（+I-LRSL 预设配置 + OOF 校准）
    # ------------------------------------------------------------------
    print("\n[3] 严格 OOF 选模系统与最终系统独立重算：")
    mult = np.array(master["post_processing_ablation"]["Final_plus_OOF_Calibration"]["multipliers_from_oof"], dtype=np.float64)
    oof_strict = oof_coupled * mult[None, :]
    te_strict = te_coupled * mult[None, :]
    pred_te_strict = np.argmax(te_strict, axis=1)
    m_strict_oof = eval_clf(y_oof, np.argmax(oof_strict, axis=1))
    m_strict_te = eval_clf(y_te, pred_te_strict)
    rep_strict = deep["strict_oof_system_ensemble_plus_cal"]
    assert abs(m_strict_te["macro_f1"] - rep_strict["test_macro_f1"]) < 1e-4
    print(f"    严格 OOF 选模 (集成+乘子 {mult.tolist()}): OOF F1={m_strict_oof['macro_f1']:.4f} | "
          f"Test Acc={m_strict_te['accuracy']:.4f} F1={m_strict_te['macro_f1']:.4f} "
          f"(CR={m_strict_te['per_class_f1'][0]:.4f}, Amb={m_strict_te['per_class_f1'][1]:.4f}, CNR={m_strict_te['per_class_f1'][2]:.4f})")

    pcols3 = ["prob_0_Clear_Reply", "prob_1_Ambivalent_Reply", "prob_2_Clear_Non-Reply"]
    champ_d = read_pred_csv(CLOUD_DIR / "final_eval" / "champion_test_predictions.csv", ["gold"] + pcols3)
    y_test_csv = champ_d["gold"].astype(int)
    p_ilrsl = np.column_stack([champ_d[c] for c in pcols3])
    pred_ilrsl = np.argmax(p_ilrsl, axis=1)
    p_final = p_ilrsl * mult[None, :]
    pred_final = np.argmax(p_final, axis=1)
    m_ilrsl = eval_clf(y_test_csv, pred_ilrsl)
    m_final = eval_clf(y_test_csv, pred_final)

    rep_ilrsl = master["post_processing_ablation"]["Ensemble_plus_Improved_LRSL"]["test"]
    rep_final = master["post_processing_ablation"]["Final_plus_OOF_Calibration"]["test"]
    diff_max = max(
        abs(m_ilrsl["accuracy"] - rep_ilrsl["accuracy"]),
        abs(m_ilrsl["macro_f1"] - rep_ilrsl["macro_f1"]),
        abs(m_final["accuracy"] - rep_final["accuracy"]),
        abs(m_final["macro_f1"] - rep_final["macro_f1"]),
    )
    assert diff_max < 1e-4, f"最终系统复算偏差过大: {diff_max}"
    print(f"    集成 + I-LRSL（预设配置）  : Test Acc={m_ilrsl['accuracy']:.4f} | Macro-F1={m_ilrsl['macro_f1']:.4f}")
    print(f"    最终系统（+OOF 类别乘子）  : Test Acc={m_final['accuracy']:.4f} | Macro-F1={m_final['macro_f1']:.4f} (diff={diff_max:.6f})")

    # 校验 final_calibrated_test_predictions.csv 与重算一致
    fin_d = read_pred_csv(CLOUD_DIR / "final_eval" / "final_calibrated_test_predictions.csv", ["prediction"])
    assert np.array_equal(fin_d["prediction"].astype(int), pred_final), "最终校准 CSV 预测列不一致"

    # ------------------------------------------------------------------
    # [4] 统计显著性检验（表 9：精确 McNemar + 10,000 次配对 Bootstrap）
    # ------------------------------------------------------------------
    print("\n[4] 统计显著性检验独立复算（测试集 n=308，10,000 次配对 Bootstrap + 精确 McNemar）：")
    lab_d = read_pred_csv(LAB_PRED_DIR / "qevasion_deberta_improved_seed42_predictions.csv", ["gold", "prediction"])
    pred_lab = lab_d["prediction"].astype(int)
    assert np.array_equal(lab_d["gold"].astype(int), y_test_csv), "前期基线 CSV 标签顺序不一致"

    sig_pairs = [
        ("最终系统 vs 前期单模(0.5756)", pred_final, pred_lab, deep["extra_significance_tests"]["FinalCal_vs_LabReport_05756"]["mcnemar_p_two_sided"]),
        ("严格OOF系统 vs 前期单模(0.5756)", pred_te_strict, pred_lab, deep["strict_oof_system_ensemble_plus_cal"]["vs_lab_05756"]["mcnemar_p"]),
        ("最终系统 vs OOF加权集成(0.6321)", pred_final, pred_te_ens, deep["extra_significance_tests"]["FinalCal_vs_EnsembleNoILRSL_06321"]["mcnemar_p_two_sided"]),
        ("集成+I-LRSL vs OOF加权集成", pred_ilrsl, pred_te_ens, deep["extra_significance_tests"]["ILRSL_vs_EnsembleNoILRSL_06321"]["mcnemar_p_two_sided"]),
    ]
    for name, pa, pb, rep_mcn_p in sig_pairs:
        wa, wb, mcn_p = exact_mcnemar_pvalue(y_test_csv, pa, pb)
        obs, lo, hi, bp = paired_bootstrap_f1(y_test_csv, pa, pb, n_boot=10000, seed=42)
        assert abs(mcn_p - rep_mcn_p) < 1e-4, f"{name} McNemar p 不一致: {mcn_p} vs {rep_mcn_p}"
        print(f"    {name:30s} | ΔF1={obs*100:+5.2f} | 95%CI=[{lo*100:+.2f},{hi*100:+.2f}] boot_p={bp:.4f} | McNemar {wa}:{wb} p={mcn_p:.4f}")

    # ------------------------------------------------------------------
    # [5] 开源大模型 Qwen2.5-3B-Instruct 独立重算（来源：预测 CSV）
    # ------------------------------------------------------------------
    print("\n[5] 开源大模型 Qwen2.5-3B-Instruct 独立重算（测试集 n=308）：")
    for tag, csv_name, jkey in [
        ("Zero-shot", "qwen3b_zero_shot_test.csv", "zero_shot"),
        ("3-shot   ", "qwen3b_few_shot_3_test.csv", "few_shot_3"),
    ]:
        qd = read_pred_csv(CLOUD_DIR / "llm_baseline" / csv_name, ["gold", "prediction"])
        qm = eval_clf(qd["gold"].astype(int), qd["prediction"].astype(int))
        rep_q = llm_json[jkey]["origin_test"]["macro_f1"]
        assert abs(qm["macro_f1"] - rep_q) < 1e-4
        print(f"    Qwen2.5-3B {tag} -> Origin Acc={qm['accuracy']:.4f} F1={qm['macro_f1']:.4f} "
              f"| +LRSL={llm_json[jkey]['plus_vanilla_lrsl_test']['macro_f1']:.4f} "
              f"| +I-LRSL={llm_json[jkey]['plus_improved_lrsl_test']['macro_f1']:.4f}")

    # ------------------------------------------------------------------
    # [6] QNLI 跨场景基线与数据效率曲线独立重算（来源：预测 CSV）
    # ------------------------------------------------------------------
    print("\n[6] QNLI 跨场景基线与数据效率曲线独立重算（官方验证集 n=5,463）：")
    for label, pth in [
        ("常数基线(全判Contains Answer)", LAB_PRED_DIR / "qnli_majority_predictions.csv"),
        ("冻结QEvasion词表+LR(n=12000)", LAB_PRED_DIR / "qnli_tfidf_frozen_vocab_predictions.csv"),
        ("QNLI重训TF-IDF+LR(n=12000) ", LAB_PRED_DIR / "qnli_tfidf_lr_adapted_predictions.csv"),
        ("10% 微调 (n=1,020)         ", CLOUD_DIR / "qnli_efficiency" / "qnli_ratio_010_test_predictions.csv"),
        ("30% 微调 (n=3,060)         ", CLOUD_DIR / "qnli_efficiency" / "qnli_ratio_030_test_predictions.csv"),
        ("100% 微调 (n=10,200)       ", CLOUD_DIR / "qnli_efficiency" / "qnli_ratio_100_test_predictions.csv"),
        ("全量训练集 (n=89,031)      ", CLOUD_DIR / "qnli_efficiency" / "qnli_full_104k_test_predictions.csv"),
    ]:
        dq = read_pred_csv(pth, ["gold", "prediction"])
        mq = eval_clf(dq["gold"].astype(int), dq["prediction"].astype(int), n_classes=2)
        print(f"    {label} -> Acc={mq['accuracy']:.4f} | Macro-F1={mq['macro_f1']:.4f}")

    # 核对 QNLI 汇总 JSON 一致性
    for row, csv_name in zip(qnli_json["curve"], [
        "qnli_ratio_010_test_predictions.csv",
        "qnli_ratio_030_test_predictions.csv",
        "qnli_ratio_100_test_predictions.csv",
        "qnli_full_104k_test_predictions.csv",
    ]):
        dq = read_pred_csv(CLOUD_DIR / "qnli_efficiency" / csv_name, ["gold", "prediction"])
        mq = eval_clf(dq["gold"].astype(int), dq["prediction"].astype(int), n_classes=2)
        assert abs(mq["macro_f1"] - row["macro_f1"]) < 1e-4

    print("\n[ALL CHECKS PASSED] 全部 6 大模块论文核心指标与统计显著性独立复算 100% 一致！")


if __name__ == "__main__":
    main()
