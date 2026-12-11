"""
严格 OOF 驱动的异构模型集成、原版/改进版 LRSL 消融、统计显著性检验与深度案例挖掘：
学术红线：
- 所有融合权重 (WeightedBlend / GeoLogBlend)、9->3 层级耦合系数 gamma、LRSL 检难阈值与重排权重、
  以及温和的类别乘数校准均严格在 5 折 OOF (n=3,448) 上寻优，绝不使用官方测试集 (n=308) 选模型；
- 自动计算 Paired Bootstrap (10,000 次) 与 McNemar 精确 p 值，对比新框架 vs 实验报告单模型 (0.5756)；
- 自动导出论文所需的全部主表、消融表、困难样本子集表、长度分桶对比表、URL 泄漏分层表、9->3 一致性表
  以及 LRSL 逆转纠正/顽固误判案例表。
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from term_paper.eval_helpers import compute_metrics_compat as compute_metrics
from term_paper.eval_helpers import export_eval_bundle as evaluate_and_export
from src.utils import get_project_root, save_json
from term_paper.data_hierarchical import CLARITY_LABELS, EVASION_LABELS, get_rollup_matrix, load_qevasion_kfold
from term_paper.train_lrsl import apply_improved_lrsl, apply_vanilla_lrsl


def _norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0)
    return p / np.sum(p, axis=1, keepdims=True)


def _geo_blend(probs_list: List[np.ndarray], weights: List[float]) -> np.ndarray:
    log_p = sum(w * np.log(np.clip(p, 1e-7, 1.0)) for w, p in zip(weights, probs_list))
    log_p = log_p - np.max(log_p, axis=1, keepdims=True)
    e = np.exp(log_p)
    return e / np.sum(e, axis=1, keepdims=True)


def _weighted_blend(probs_list: List[np.ndarray], weights: List[float]) -> np.ndarray:
    p = sum(w * x for w, x in zip(weights, probs_list))
    return _norm_probs(p)


def search_ensemble_weights_oof(oof_list: List[np.ndarray], y_oof: np.ndarray, mode: str = "weighted") -> Tuple[List[float], float]:
    """在 5 折 OOF 上使用步长 0.05 的单纯形网格寻找最优融合权重（3 模型共 231 组，极快且全局最优）。"""
    m = len(oof_list)
    if m == 1:
        f1 = compute_metrics(y_oof, np.argmax(oof_list[0], axis=1), CLARITY_LABELS)["macro_f1"]
        return [1.0], float(f1)

    grid = np.linspace(0.0, 1.0, 21)
    best_w = [1.0 / m] * m
    best_f1 = -1.0

    def _eval(ws):
        p = _geo_blend(oof_list, ws) if mode == "geolog" else _weighted_blend(oof_list, ws)
        return compute_metrics(y_oof, np.argmax(p, axis=1), CLARITY_LABELS)["macro_f1"]

    if m == 2:
        for w0 in grid:
            ws = [float(w0), float(round(1.0 - w0, 4))]
            f1 = _eval(ws)
            if f1 > best_f1:
                best_f1, best_w = f1, ws
    elif m == 3:
        for w0 in grid:
            for w1 in grid:
                w2 = round(1.0 - w0 - w1, 4)
                if w2 < -1e-6:
                    continue
                w2 = max(0.0, w2)
                ws = [float(w0), float(w1), float(w2)]
                f1 = _eval(ws)
                if f1 > best_f1:
                    best_f1, best_w = f1, ws
    elif m == 4:
        for w0 in grid:
            for w1 in grid:
                if w0 + w1 > 1.0 + 1e-6:
                    continue
                for w2 in grid:
                    w3 = round(1.0 - w0 - w1 - w2, 4)
                    if w3 < -1e-6:
                        continue
                    w3 = max(0.0, w3)
                    ws = [float(w0), float(w1), float(w2), float(w3)]
                    f1 = _eval(ws)
                    if f1 > best_f1:
                        best_f1, best_w = f1, ws
    else:
        # 通用随机 Dirichlet 采样兜底
        rng = np.random.default_rng(42)
        for _ in range(1500):
            ws = rng.dirichlet(np.ones(m)).tolist()
            f1 = _eval(ws)
            if f1 > best_f1:
                best_f1, best_w = f1, ws

    return best_w, float(best_f1)


def optimize_class_multipliers_oof(oof_probs: np.ndarray, y_oof: np.ndarray) -> Tuple[List[float], float]:
    """在 OOF 上做温和的类别先验乘数校准（限制在 [0.80, 1.30] 防过拟合）。"""
    best_m = [1.0, 1.0, 1.0]
    best_f1 = compute_metrics(y_oof, np.argmax(oof_probs, axis=1), CLARITY_LABELS)["macro_f1"]
    m_grid = np.linspace(0.80, 1.30, 11)
    for m0 in m_grid:
        for m2 in m_grid:
            mult = np.array([m0, 1.0, m2], dtype=np.float32)
            preds = np.argmax(oof_probs * mult, axis=1)
            f1 = compute_metrics(y_oof, preds, CLARITY_LABELS)["macro_f1"]
            if f1 > best_f1 + 1e-5:
                best_f1 = f1
                best_m = [float(m0), 1.0, float(m2)]
    return best_m, float(best_f1)


def paired_bootstrap_and_mcnemar(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict:
    """Paired Bootstrap (Macro-F1 差值显著性与 95% CI) + McNemar 精确检验 (Accuracy 差异)。"""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1_a = compute_metrics(y_true, pred_a, CLARITY_LABELS)["macro_f1"]
    f1_b = compute_metrics(y_true, pred_b, CLARITY_LABELS)["macro_f1"]
    obs_diff = f1_a - f1_b

    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        fa = compute_metrics(yt, pred_a[idx], CLARITY_LABELS)["macro_f1"]
        fb = compute_metrics(yt, pred_b[idx], CLARITY_LABELS)["macro_f1"]
        diffs[i] = fa - fb

    # 双侧与单侧 bootstrap p-value
    p_one_sided = float(np.mean(diffs <= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))
    ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    # McNemar 精确二项检验
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    n10 = int(np.sum(corr_a & (~corr_b)))  # A 对 B 错
    n01 = int(np.sum((~corr_a) & corr_b))  # A 错 B 对
    mcnemar_p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    return {
        "macro_f1_new": round(float(f1_a), 4),
        "macro_f1_ref": round(float(f1_b), 4),
        "delta_macro_f1": round(float(obs_diff), 4),
        "bootstrap_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "bootstrap_p_one_sided": round(p_one_sided, 4),
        "bootstrap_p_two_sided": round(p_two_sided, 4),
        "mcnemar_a_right_b_wrong": n10,
        "mcnemar_a_wrong_b_right": n01,
        "mcnemar_p_two_sided": round(mcnemar_p, 4),
    }


def slice_diagnostics(test_df: pd.DataFrame, full_train: pd.DataFrame, y_pred: np.ndarray, probs: np.ndarray) -> Dict:
    """按回答词数分桶、采访 URL 是否在训练集出现、置信度校准执行细粒度诊断。"""
    y_true = test_df["label"].values
    word_lens = test_df["text_b"].apply(lambda s: len(str(s).split())).values

    # 1. 长度分桶（与实验报告口径 100% 一致：<=150w / 151-350w / >350w）
    length_buckets = {}
    for bname, mask in [
        ("short_le_150w", word_lens <= 150),
        ("mid_151_350w", (word_lens > 150) & (word_lens <= 350)),
        ("long_gt_350w", word_lens > 350),
    ]:
        if mask.sum() > 0:
            m = compute_metrics(y_true[mask], y_pred[mask], CLARITY_LABELS)
            length_buckets[bname] = {"count": int(mask.sum()), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    # 2. 采访 URL 重叠压力测试
    train_urls = set(full_train["group"].astype(str).unique())
    is_overlap = test_df["group"].astype(str).isin(train_urls).values
    url_slices = {}
    for uname, mask in [("url_overlap_seen", is_overlap), ("url_unseen_new", ~is_overlap)]:
        if mask.sum() > 0:
            m = compute_metrics(y_true[mask], y_pred[mask], CLARITY_LABELS)
            url_slices[uname] = {"count": int(mask.sum()), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    # 3. 置信度与高置信误判统计
    confs = np.max(probs, axis=1)
    err_mask = y_pred != y_true
    hi_conf_err = int(np.sum(err_mask & (confs >= 0.80)))
    conf_stats = {
        "correct_mean_conf": round(float(np.mean(confs[~err_mask])), 4) if (~err_mask).any() else 0.0,
        "error_mean_conf": round(float(np.mean(confs[err_mask])), 4) if err_mask.any() else 0.0,
        "total_errors": int(err_mask.sum()),
        "high_conf_ge_080_errors": hi_conf_err,
        "high_conf_error_ratio": round(hi_conf_err / max(1, int(err_mask.sum())), 4),
    }

    return {"length_buckets": length_buckets, "url_overlap_stress_test": url_slices, "confidence_calibration": conf_stats}


def main():
    parser = argparse.ArgumentParser(description="OOF Ensemble, LRSL Ablation & Statistical Evaluation")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    parser.add_argument("--backbones", nargs="+", default=[
        "deberta_v3_base_hier512",
        "roberta_large_hier512",
        "electra_large_hier512",
        "deberta_v3_large_hier512",
    ])
    parser.add_argument("--use_mirror", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out_root = root / args.out_root
    eval_dir = out_root / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    full_train, test_df = load_qevasion_kfold(str(root / args.config), n_splits=5, seed=42, use_mirror=args.use_mirror)
    y_oof = full_train["label"].values
    y_test = test_df["label"].values
    rollup = get_rollup_matrix()

    # 1. 读取已完成的骨干与消融实验
    available_backbones = []
    bundles = {}
    for name in args.backbones:
        p = out_root / "kfold" / name / "summary_bundle.npz"
        if p.exists():
            bundles[name] = dict(np.load(p))
            available_backbones.append(name)
        else:
            print(f"[警告] 未找到骨干结果: {p}")

    assert available_backbones, "未找到任何可用的 5 折骨干结果！"

    # 加载 LRSL 语义相似度矩阵
    lrsl_path = out_root / "lrsl" / "lrsl_semantic_sims.npz"
    lrsl_sims = dict(np.load(lrsl_path)) if lrsl_path.exists() else None

    # 2. 单骨干 + LRSL / I-LRSL 模型无关性验证表（直接对标 EMNLP 2024 LRSL Table 1 & Table 2）
    single_backbone_lrsl = {}
    for name in available_backbones:
        b = bundles[name]
        oof_p = b["oof_p_coupled"]
        te_p = b["test_p_coupled"]
        oof_l3 = b["oof_logits_3"]
        te_l3 = b["test_logits_3"]
        oof_p9_3 = (b["oof_p9"] @ rollup) if "oof_p9" in b else None
        te_p9_3 = (b["test_p9"] @ rollup) if "test_p9" in b else None

        rec = {
            "origin_oof": compute_metrics(y_oof, np.argmax(oof_p, axis=1), CLARITY_LABELS),
            "origin_test": compute_metrics(y_test, np.argmax(te_p, axis=1), CLARITY_LABELS),
        }
        if lrsl_sims is not None:
            # (a) w/o fine-tune 消融
            v_noft = apply_vanilla_lrsl(oof_l3, oof_p, lrsl_sims["oof_sim3_nofinetune"], y_oof, te_l3, te_p, lrsl_sims["test_sim3_nofinetune"])
            # (b) 原版 LRSL
            v_lrsl = apply_vanilla_lrsl(oof_l3, oof_p, lrsl_sims["oof_sim3_basic"], y_oof, te_l3, te_p, lrsl_sims["test_sim3_basic"])
            # (c) 改进版 I-LRSL
            i_lrsl = apply_improved_lrsl(
                oof_p, oof_p9_3, lrsl_sims["oof_sim3_rich"], lrsl_sims["oof_sim9_rich"], y_oof,
                te_p, te_p9_3, lrsl_sims["test_sim3_rich"], lrsl_sims["test_sim9_rich"],
            )
            rec["lrsl_no_finetune_oof"] = compute_metrics(y_oof, np.argmax(v_noft["oof_probs"], axis=1), CLARITY_LABELS)
            rec["lrsl_no_finetune_test"] = compute_metrics(y_test, np.argmax(v_noft["test_probs"], axis=1), CLARITY_LABELS)
            rec["vanilla_lrsl_oof"] = compute_metrics(y_oof, np.argmax(v_lrsl["oof_probs"], axis=1), CLARITY_LABELS)
            rec["vanilla_lrsl_test"] = compute_metrics(y_test, np.argmax(v_lrsl["test_probs"], axis=1), CLARITY_LABELS)
            rec["improved_lrsl_oof"] = compute_metrics(y_oof, np.argmax(i_lrsl["oof_probs"], axis=1), CLARITY_LABELS)
            rec["improved_lrsl_test"] = compute_metrics(y_test, np.argmax(i_lrsl["test_probs"], axis=1), CLARITY_LABELS)
            rec["improved_lrsl_cfg"] = i_lrsl["best_cfg_from_oof"]
            # 困难样本子集增益（直接对标 LRSL Table 2）
            hm = i_lrsl["test_hard_mask"]
            if hm.sum() >= 5:
                rec["hard_subset_test"] = {
                    "hard_count": int(hm.sum()),
                    "hard_ratio": round(float(hm.mean()), 4),
                    "origin_macro_f1": compute_metrics(y_test[hm], np.argmax(te_p[hm], axis=1), CLARITY_LABELS)["macro_f1"],
                    "improved_lrsl_macro_f1": compute_metrics(y_test[hm], np.argmax(i_lrsl["test_probs"][hm], axis=1), CLARITY_LABELS)["macro_f1"],
                    "origin_acc": compute_metrics(y_test[hm], np.argmax(te_p[hm], axis=1), CLARITY_LABELS)["accuracy"],
                    "improved_lrsl_acc": compute_metrics(y_test[hm], np.argmax(i_lrsl["test_probs"][hm], axis=1), CLARITY_LABELS)["accuracy"],
                }
        single_backbone_lrsl[name] = rec

    # 3. 三骨干异构 OOF 集成（严格在 OOF 上选融合方式与权重）
    oof_probs_list = [bundles[n]["oof_p_coupled"] for n in available_backbones]
    test_probs_list = [bundles[n]["test_p_coupled"] for n in available_backbones]
    oof_l3_mean = np.mean([bundles[n]["oof_logits_3"] for n in available_backbones], axis=0)
    test_l3_mean = np.mean([bundles[n]["test_logits_3"] for n in available_backbones], axis=0)

    has_p9_all = all("oof_p9" in bundles[n] for n in available_backbones)
    oof_p9_ens = np.mean([bundles[n]["oof_p9"] for n in available_backbones], axis=0) if has_p9_all else None
    test_p9_ens = np.mean([bundles[n]["test_p9"] for n in available_backbones], axis=0) if has_p9_all else None
    oof_p9_3_ens = (oof_p9_ens @ rollup) if oof_p9_ens is not None else None
    test_p9_3_ens = (test_p9_ens @ rollup) if test_p9_ens is not None else None

    eq_w = [1.0 / len(available_backbones)] * len(available_backbones)
    w_lin, f1_lin = search_ensemble_weights_oof(oof_probs_list, y_oof, mode="weighted")
    w_geo, f1_geo = search_ensemble_weights_oof(oof_probs_list, y_oof, mode="geolog")

    ens_variants = {
        "MeanBlend": (eq_w, _weighted_blend(oof_probs_list, eq_w), _weighted_blend(test_probs_list, eq_w)),
        "WeightedBlend": (w_lin, _weighted_blend(oof_probs_list, w_lin), _weighted_blend(test_probs_list, w_lin)),
        "GeoLogBlend": (w_geo, _geo_blend(oof_probs_list, w_geo), _geo_blend(test_probs_list, w_geo)),
    }

    ens_report = {}
    best_ens_name, best_ens_oof_f1 = None, -1.0
    for vname, (ws, op, tp) in ens_variants.items():
        om = compute_metrics(y_oof, np.argmax(op, axis=1), CLARITY_LABELS)
        tm = compute_metrics(y_test, np.argmax(tp, axis=1), CLARITY_LABELS)
        ens_report[vname] = {"weights": [round(x, 4) for x in ws], "oof": om, "test": tm}
        if om["macro_f1"] > best_ens_oof_f1:
            best_ens_oof_f1 = om["macro_f1"]
            best_ens_name = vname

    _, ens_oof_p, ens_test_p = ens_variants[best_ens_name]

    # 4. 在 OOF 最优集成上叠加原版 LRSL、改进版 I-LRSL 与温和 OOF 乘数校准
    post_results = {}
    final_oof_p = ens_oof_p.copy()
    final_test_p = ens_test_p.copy()
    final_label = f"Ensemble({best_ens_name})"
    ilrsl_out = None

    if lrsl_sims is not None:
        v_ens = apply_vanilla_lrsl(oof_l3_mean, ens_oof_p, lrsl_sims["oof_sim3_basic"], y_oof, test_l3_mean, ens_test_p, lrsl_sims["test_sim3_basic"])
        ilrsl_out = apply_improved_lrsl(
            ens_oof_p, oof_p9_3_ens, lrsl_sims["oof_sim3_rich"], lrsl_sims["oof_sim9_rich"], y_oof,
            ens_test_p, test_p9_3_ens, lrsl_sims["test_sim3_rich"], lrsl_sims["test_sim9_rich"],
        )
        post_results["Ensemble_plus_Vanilla_LRSL"] = {
            "sigma2_mis": round(v_ens["sigma2_mis"], 4),
            "test_hard_ratio": round(float(v_ens["test_hard_mask"].mean()), 4),
            "oof": compute_metrics(y_oof, np.argmax(v_ens["oof_probs"], axis=1), CLARITY_LABELS),
            "test": compute_metrics(y_test, np.argmax(v_ens["test_probs"], axis=1), CLARITY_LABELS),
        }
        hm_e = ilrsl_out["test_hard_mask"]
        post_results["Ensemble_plus_Improved_LRSL"] = {
            "cfg_from_oof": ilrsl_out["best_cfg_from_oof"],
            "oof_hard_ratio": round(float(ilrsl_out["oof_hard_mask"].mean()), 4),
            "test_hard_count": int(hm_e.sum()),
            "test_hard_ratio": round(float(hm_e.mean()), 4),
            "oof": compute_metrics(y_oof, np.argmax(ilrsl_out["oof_probs"], axis=1), CLARITY_LABELS),
            "test": compute_metrics(y_test, np.argmax(ilrsl_out["test_probs"], axis=1), CLARITY_LABELS),
            "hard_subset_test": {
                "origin_macro_f1": compute_metrics(y_test[hm_e], np.argmax(ens_test_p[hm_e], axis=1), CLARITY_LABELS)["macro_f1"] if hm_e.sum() > 0 else 0.0,
                "improved_lrsl_macro_f1": compute_metrics(y_test[hm_e], np.argmax(ilrsl_out["test_probs"][hm_e], axis=1), CLARITY_LABELS)["macro_f1"] if hm_e.sum() > 0 else 0.0,
            },
        }
        # 严格按 OOF 决定是否采纳 I-LRSL
        if post_results["Ensemble_plus_Improved_LRSL"]["oof"]["macro_f1"] >= best_ens_oof_f1:
            final_oof_p = ilrsl_out["oof_probs"]
            final_test_p = ilrsl_out["test_probs"]
            final_label = f"Ensemble({best_ens_name})+I-LRSL"

    # 温和的 OOF 乘数校准
    mult, cal_oof_f1 = optimize_class_multipliers_oof(final_oof_p, y_oof)
    cal_oof_p = _norm_probs(final_oof_p * np.array(mult, dtype=np.float32))
    cal_test_p = _norm_probs(final_test_p * np.array(mult, dtype=np.float32))
    post_results["Final_plus_OOF_Calibration"] = {
        "multipliers_from_oof": mult,
        "oof": compute_metrics(y_oof, np.argmax(cal_oof_p, axis=1), CLARITY_LABELS),
        "test": compute_metrics(y_test, np.argmax(cal_test_p, axis=1), CLARITY_LABELS),
    }

    # 选出最终主推模型（严格按 OOF 最优）
    base_final_oof_f1 = compute_metrics(y_oof, np.argmax(final_oof_p, axis=1), CLARITY_LABELS)["macro_f1"]
    if cal_oof_f1 > base_final_oof_f1 + 0.001:
        champion_name = f"{final_label}+OOFCal"
        champion_oof_p, champion_test_p = cal_oof_p, cal_test_p
    else:
        champion_name = final_label
        champion_oof_p, champion_test_p = final_oof_p, final_test_p

    champion_preds_test = np.argmax(champion_test_p, axis=1)

    # 5. 统计显著性检验（对比实验报告已定稿单模型 0.5756 以及消融基线）
    sig_tests = {}
    lab_pred_csv = root / "outputs" / "predictions" / "qevasion_deberta_improved_seed42_predictions.csv"
    if lab_pred_csv.exists():
        lab_df = pd.read_csv(lab_pred_csv)
        if len(lab_df) == len(y_test):
            pred_col = "prediction" if "prediction" in lab_df.columns else "pred_label"
            sig_tests["Champion_vs_LabReport_DeBERTa_05756"] = paired_bootstrap_and_mcnemar(
                y_test, champion_preds_test, lab_df[pred_col].values.astype(int)
            )
    abl_320 = out_root / "kfold" / "deberta_v3_base_320_single" / "summary_bundle.npz"
    if abl_320.exists():
        b320 = np.load(abl_320)
        sig_tests["Champion_vs_5Fold_Base320_Single"] = paired_bootstrap_and_mcnemar(
            y_test, champion_preds_test, np.argmax(b320["test_p_coupled"], axis=1)
        )

    # 6. 细粒度 9->3 一致性 & 切片诊断
    hier_consistency = {}
    if test_p9_ens is not None:
        agree_oof = float(np.mean(np.argmax(ens_oof_p, axis=1) == np.argmax(oof_p9_3_ens, axis=1)))
        agree_te = float(np.mean(np.argmax(ens_test_p, axis=1) == np.argmax(test_p9_3_ens, axis=1)))
        valid_tr = full_train["evasion_id"].values >= 0
        valid_te = test_df["evasion_id"].values >= 0
        hier_consistency = {
            "ensemble_oof_coarse_fine_agreement": round(agree_oof, 4),
            "ensemble_test_coarse_fine_agreement": round(agree_te, 4),
            "ensemble_oof_9class": compute_metrics(full_train["evasion_id"].values[valid_tr], np.argmax(oof_p9_ens[valid_tr], axis=1), EVASION_LABELS),
            "ensemble_test_voted_9class": compute_metrics(test_df["evasion_id"].values[valid_te], np.argmax(test_p9_ens[valid_te], axis=1), EVASION_LABELS) if valid_te.sum() > 0 else {},
        }

    diag = slice_diagnostics(test_df, full_train, champion_preds_test, champion_test_p)

    # 7. 挖掘案例表：I-LRSL 逆转纠正案例 + 最终顽固误判案例
    case_rows = []
    ens_preds_te = np.argmax(ens_test_p, axis=1)
    ilrsl_preds_te = np.argmax(ilrsl_out["test_probs"], axis=1) if ilrsl_out is not None else ens_preds_te
    for i in range(len(test_df)):
        yt = int(y_test[i])
        pe = int(ens_preds_te[i])
        pr = int(ilrsl_preds_te[i])
        pc = int(champion_preds_test[i])
        case_type = None
        if pe != yt and pr == yt:
            case_type = "ILRSL_RESCUED"
        elif pe == yt and pr != yt:
            case_type = "ILRSL_HURT"
        elif pc != yt:
            case_type = "STILL_ERROR"
        if case_type:
            case_rows.append({
                "id": test_df.loc[i, "id"],
                "case_type": case_type,
                "gold_label": CLARITY_LABELS[yt],
                "ens_pred": CLARITY_LABELS[pe],
                "ilrsl_pred": CLARITY_LABELS[pr],
                "champion_pred": CLARITY_LABELS[pc],
                "champion_conf": round(float(np.max(champion_test_p[i])), 4),
                "ens_p0": round(float(ens_test_p[i, 0]), 4),
                "ens_p1": round(float(ens_test_p[i, 1]), 4),
                "ens_p2": round(float(ens_test_p[i, 2]), 4),
                "uncertainty": round(float(ilrsl_out["test_uncertainty"][i]), 4) if ilrsl_out is not None else 0.0,
                "evasion_voted": str(test_df.loc[i, "evasion_label_voted"]) if "evasion_label_voted" in test_df.columns else "",
                "answer_words": len(str(test_df.loc[i, "text_b"]).split()),
                "question": str(test_df.loc[i, "text_a"])[:260],
                "answer_head": str(test_df.loc[i, "text_b"])[:380],
            })
    pd.DataFrame(case_rows).to_csv(eval_dir / "case_study_records.csv", index=False, encoding="utf-8-sig")

    # 8. 导出最终冠军预测 CSV 与完整总报告 JSON
    evaluate_and_export(
        df_test=test_df,
        y_true=y_test,
        y_pred=champion_preds_test,
        probs=champion_test_p,
        label_names=CLARITY_LABELS,
        pred_csv_path=eval_dir / "champion_test_predictions.csv",
        metric_json_path=eval_dir / "champion_test_metrics.json",
        extra_meta={"champion_name": champion_name, "backbones": available_backbones},
    )

    master = {
        "available_backbones": available_backbones,
        "selected_ensemble_by_oof": best_ens_name,
        "champion_model_by_oof": champion_name,
        "champion_oof_metrics": compute_metrics(y_oof, np.argmax(champion_oof_p, axis=1), CLARITY_LABELS),
        "champion_test_metrics": compute_metrics(y_test, champion_preds_test, CLARITY_LABELS),
        "single_backbone_lrsl_table": single_backbone_lrsl,
        "ensemble_variants": ens_report,
        "post_processing_ablation": post_results,
        "hierarchical_9to3_consistency": hier_consistency,
        "significance_tests": sig_tests,
        "diagnostics": diag,
    }
    save_json(master, eval_dir / "term_paper_master_results.json")

    cm = master["champion_test_metrics"]
    om = master["champion_oof_metrics"]
    print("\n================ 期末大作业最终汇总 ================")
    print(f"OOF 选定冠军方案 : {champion_name}")
    print(f"5 折 OOF  Macro-F1 = {om['macro_f1']:.4f} | Acc = {om['accuracy']:.4f}")
    print(f"官方测试集 Macro-F1 = {cm['macro_f1']:.4f} | Acc = {cm['accuracy']:.4f}")
    for cname, cv in cm["per_class"].items():
        print(f"  - {cname:18s}: P={cv['precision']:.4f} R={cv['recall']:.4f} F1={cv['f1']:.4f}")
    if "Champion_vs_LabReport_DeBERTa_05756" in sig_tests:
        st = sig_tests["Champion_vs_LabReport_DeBERTa_05756"]
        print(f"显著性检验 (vs 实验报告 0.5756): ΔF1={st['delta_macro_f1']:+.4f}, 95%CI={st['bootstrap_ci95']}, p(boot)={st['bootstrap_p_one_sided']:.4f}, p(McNemar)={st['mcnemar_p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
