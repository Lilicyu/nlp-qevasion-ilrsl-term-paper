"""
云端 GPU (NVIDIA A10 24 GB, 原生 BF16/TF32) 期末大作业全流程一键总控脚本（全程断点续跑）：
依次执行：
  Stage 1: 净消融对照 A — DeBERTa-v3-base 5 折 (320 Head+Tail, 单任务 3 类)
  Stage 2: 净消融对照 B — DeBERTa-v3-base 5 折 (512 提问感知截断, 单任务 3 类)
  Stage 3: 骨干 1 完整版 — DeBERTa-v3-base 5 折 (512 提问感知截断 + 9->3 层级多任务)
  Stage 4: 骨干 2 完整版 — RoBERTa-large 5 折 (512 提问感知截断 + 9->3 层级多任务, BF16)
  Stage 5: 骨干 3 完整版 — ELECTRA-large 5 折 (512 提问感知截断 + 9->3 层级多任务, BF16)
  Stage 6: 骨干 4 完整版 — DeBERTa-v3-large 5 折 (512 提问感知截断 + 9->3 层级多任务, FP32+TF32)
  Stage 7: 零泄漏 5 折 LRSL & 改进版 I-LRSL (BGE-base MNRL 语义空间微调)
  Stage 8: 开源大模型对照 — Qwen2.5-3B-Instruct (Zero-shot / 3-shot + LRSL 纠偏)
  Stage 9: 严格 OOF 4 异构骨干集成 + 原版/改进版 LRSL 消融 + 统计显著性检验 + 案例挖掘
  Stage 10: 跨场景 QNLI 数据效率曲线 (10% / 30% / 100%) + 10% 低资源跨场景 LRSL 验证
  最后自动打包所有实验结果 JSON/CSV/NPZ 为 term_paper_results_a10.zip 便于回传本地
"""

import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def run_step(title: str, cmd: list):
    print("\n" + "=" * 76)
    print(f">>> {title}")
    print(">>> CMD:", " ".join(cmd))
    print("=" * 76, flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"<<< 完成 {title} | 耗时 {time.time()-t0:.1f}s", flush=True)


def pack_results(project_root: Path, out_root: str = "outputs_term_paper"):
    src_dir = project_root / out_root
    zip_path = project_root / "term_paper_results_a10.zip"
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(project_root))
                count += 1
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\n[打包完成] {zip_path} | 文件数={count} | 大小={size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Run full Term Paper experiments on A10 GPU")
    parser.add_argument("--use_mirror", action="store_true", help="启用 hf-mirror 镜像加速下载")
    parser.add_argument("--skip_ablations", action="store_true", help="跳过两组 base 消融对照以节省 ~7 分钟")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    args = parser.parse_args()

    py = sys.executable
    root = Path(__file__).resolve().parent.parent
    mirror_flag = ["--use_mirror"] if args.use_mirror else []

    t_all = time.time()

    if not args.skip_ablations:
        # Stage 1: 净消融 A (320 首尾截断 + 仅 3 类单任务)
        run_step(
            "Stage 1/10: 消融 A — DeBERTa-v3-base 5折 (320 Head+Tail, 单任务)",
            [
                py, "-m", "term_paper.train_kfold_hier",
                "--exp_name", "deberta_v3_base_320_single",
                "--model_name", "microsoft/deberta-v3-base",
                "--max_length", "320", "--truncation_mode", "head_tail", "--no_hier",
                "--epochs", "5", "--batch_size", "8", "--grad_accum", "2", "--lr", "2e-5",
                "--out_root", args.out_root,
            ] + mirror_flag,
        )

        # Stage 2: 净消融 B (512 提问感知截断 + 仅 3 类单任务)
        run_step(
            "Stage 2/10: 消融 B — DeBERTa-v3-base 5折 (512 Query-Aware, 单任务)",
            [
                py, "-m", "term_paper.train_kfold_hier",
                "--exp_name", "deberta_v3_base_512_single",
                "--model_name", "microsoft/deberta-v3-base",
                "--max_length", "512", "--truncation_mode", "query_aware", "--no_hier",
                "--epochs", "5", "--batch_size", "8", "--grad_accum", "2", "--lr", "2e-5",
                "--out_root", args.out_root,
            ] + mirror_flag,
        )

    # Stage 3: 骨干 1 完整版 — DeBERTa-v3-base (512 Query-Aware + 9->3 层级多任务)
    run_step(
        "Stage 3/10: 骨干 1 — DeBERTa-v3-base 5折 (512 Query-Aware + 9->3 层级多任务)",
        [
            py, "-m", "term_paper.train_kfold_hier",
            "--exp_name", "deberta_v3_base_hier512",
            "--model_name", "microsoft/deberta-v3-base",
            "--max_length", "512", "--truncation_mode", "query_aware",
            "--epochs", "5", "--batch_size", "8", "--grad_accum", "2", "--lr", "2e-5",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 4: 骨干 2 完整版 — RoBERTa-large (512 Query-Aware + 9->3 层级多任务, A10 BF16)
    run_step(
        "Stage 4/10: 骨干 2 — RoBERTa-large 5折 (512 Query-Aware + 9->3 层级多任务)",
        [
            py, "-m", "term_paper.train_kfold_hier",
            "--exp_name", "roberta_large_hier512",
            "--model_name", "FacebookAI/roberta-large",
            "--max_length", "512", "--truncation_mode", "query_aware",
            "--epochs", "5", "--batch_size", "8", "--grad_accum", "2", "--lr", "1.2e-5",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 5: 骨干 3 完整版 — ELECTRA-large (判别式 RTD 预训练，架构与词表高度互补)
    run_step(
        "Stage 5/10: 骨干 3 — ELECTRA-large 5折 (512 Query-Aware + 9->3 层级多任务)",
        [
            py, "-m", "term_paper.train_kfold_hier",
            "--exp_name", "electra_large_hier512",
            "--model_name", "google/electra-large-discriminator",
            "--max_length", "512", "--truncation_mode", "query_aware",
            "--epochs", "5", "--batch_size", "8", "--grad_accum", "2", "--lr", "1.5e-5",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 6: 骨干 4 完整版 — DeBERTa-v3-large (512 Query-Aware + 9->3 层级多任务, A10 TF32 + GradCkpt)
    run_step(
        "Stage 6/10: 骨干 4 — DeBERTa-v3-large 5折 (512 Query-Aware + 9->3 层级多任务)",
        [
            py, "-m", "term_paper.train_kfold_hier",
            "--exp_name", "deberta_v3_large_hier512",
            "--model_name", "microsoft/deberta-v3-large",
            "--max_length", "512", "--truncation_mode", "query_aware",
            "--epochs", "4", "--batch_size", "4", "--grad_accum", "4", "--lr", "1.1e-5",
            "--grad_ckpt",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 7: 5 折零泄漏 LRSL & 改进版 I-LRSL (BGE-base MNRL 微调)
    run_step(
        "Stage 7/10: LRSL & 改进版 I-LRSL (5折折内 MNRL 语义空间微调)",
        [
            py, "-m", "term_paper.train_lrsl",
            "--source_exp", "deberta_v3_large_hier512",
            "--embed_model", "BAAI/bge-base-en-v1.5",
            "--epochs", "3", "--batch_size", "16",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 8: 开源指令大模型对照 (Qwen2.5-3B-Instruct 零样本/3-shot + 小嵌入纠偏验证)
    try:
        run_step(
            "Stage 8/10: 开源大模型对照 — Qwen2.5-3B-Instruct (Zero-shot / 3-shot + LRSL 纠偏)",
            [
                py, "-m", "term_paper.run_llm_baseline",
                "--model_name", "Qwen/Qwen2.5-3B-Instruct",
                "--out_root", args.out_root,
            ] + mirror_flag,
        )
    except Exception as exc:
        print(f"[提示] LLM 对照基线遇到异常已跳过（不影响主实验）: {exc}", flush=True)

    # Stage 9: 严格 OOF 4 骨干异构集成 + LRSL 消融 + 统计显著性检验 + 案例挖掘
    run_step(
        "Stage 9/10: OOF 4 异构骨干集成、LRSL 消融与统计显著性检验",
        [
            py, "-m", "term_paper.ensemble_and_eval",
            "--backbones",
            "deberta_v3_base_hier512",
            "roberta_large_hier512",
            "electra_large_hier512",
            "deberta_v3_large_hier512",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    # Stage 10: QNLI 跨场景数据效率曲线 (10% / 30% / 100%) + 10% 低资源 LRSL 验证
    run_step(
        "Stage 10/10: QNLI 跨场景数据效率曲线 (10% / 30% / 100%) + 10% LRSL",
        [
            py, "-m", "term_paper.run_qnli_efficiency",
            "--ratios", "0.10", "0.30", "1.00",
            "--batch_size", "16", "--lr", "2e-5",
            "--out_root", args.out_root,
        ] + mirror_flag,
    )

    pack_results(root, args.out_root)
    print(f"\n====== 全部期末大作业实验圆满完成！总耗时 {(time.time()-t_all)/60:.1f} 分钟 ======")


if __name__ == "__main__":
    main()
