"""LambdaFlow CLI 入口。"""
import argparse
import json
import sys
from pathlib import Path
from typing import List

import torch
from transformers import GPT2Config

from lambda_flow.core.config import LambdaFlowConfig
from lambda_flow.inference import LambdaFlowInference
from lambda_flow.training.trainer import train_mvp, run_experiment_protocol
from lambda_flow.training.evaluators import (
    evaluate_perplexity,
    evaluate_perplexity_by_frequency,
    evaluate_baseline_gpt2,
)
from lambda_flow.utils.data import WikiText2Dataset
from lambda_flow.utils.checkpoint import CheckpointManager
from lambda_flow.models.lambda_transformer import LambdaTransformer

from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer


# ============================================================================
# Parser Builder
# ============================================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lambda-flow",
        description="Λ-Flow: Modular Lambda-Transformer Framework for OOD Detection and Hallucination Assessment",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # detect
    detect_parser = subparsers.add_parser(
        "detect", help="Detect uncertainty and hallucination risk in a single text."
    )
    detect_parser.add_argument(
        "--model", "--checkpoint", dest="checkpoint", type=str, required=True,
        help="Path to model checkpoint (e.g. lambda_0.1_checkpoint.pt)."
    )
    detect_parser.add_argument(
        "--input", type=str, required=True,
        help="Input text to analyze."
    )
    detect_parser.add_argument(
        "--device", type=str, default="auto",
        help="Inference device: auto|cuda|cpu (default: auto)."
    )
    detect_parser.add_argument(
        "--max-length", type=int, default=512,
        help="Max token length (default: 512)."
    )
    detect_parser.add_argument(
        "--output", type=str, default=None,
        help="Optional JSON file to save results."
    )

    # batch-detect
    batch_parser = subparsers.add_parser(
        "batch-detect", help="Batch detect uncertainty for multiple texts."
    )
    batch_parser.add_argument(
        "--model", "--checkpoint", dest="checkpoint", type=str, required=True,
        help="Path to model checkpoint."
    )
    batch_parser.add_argument(
        "--input-file", type=str, required=True,
        help="Path to text file (one text per line)."
    )
    batch_parser.add_argument(
        "--output", type=str, required=True,
        help="Path to output JSON file."
    )
    batch_parser.add_argument(
        "--device", type=str, default="auto",
        help="Inference device: auto|cuda|cpu."
    )
    batch_parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Progress granularity (default: 4)."
    )
    batch_parser.add_argument(
        "--max-length", type=int, default=512,
        help="Max token length per text (default: 512)."
    )

    # train
    train_parser = subparsers.add_parser(
        "train", help="Train a Lambda-Transformer model."
    )
    train_parser.add_argument(
        "--config", type=str, default=None,
        help="Path to JSON/YAML config file."
    )
    train_parser.add_argument(
        "--output-dir", type=str, default=".",
        help="Directory to save checkpoints and logs (default: .)."
    )
    train_parser.add_argument(
        "--lambda-scale", type=float, default=0.1,
        help="Lambda scale for metric tensor (default: 0.1)."
    )
    train_parser.add_argument(
        "--use-cgl", action="store_true", default=False,
        help="Enable CGL reaction term."
    )
    train_parser.add_argument(
        "--num-steps", type=int, default=5000,
        help="Training steps (default: 5000)."
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=2,
        help="Batch size (default: 2)."
    )
    train_parser.add_argument(
        "--device", type=str, default="cuda",
        help="Training device (default: cuda)."
    )
    train_parser.add_argument(
        "--lr", type=float, default=5e-5,
        help="Learning rate (default: 5e-5)."
    )
    train_parser.add_argument(
        "--use-fp16", action="store_true", default=True,
        help="Use FP16 mixed precision."
    )
    train_parser.add_argument(
        "--eval-interval", type=int, default=500,
        help="Validation interval (default: 500)."
    )
    train_parser.add_argument(
        "--protocol", action="store_true",
        help="Run full experiment protocol (sanity check + lambda scan)."
    )

    # eval
    eval_parser = subparsers.add_parser(
        "eval", help="Evaluate a trained model on a dataset."
    )
    eval_parser.add_argument(
        "--model", "--checkpoint", dest="checkpoint", type=str, required=True,
        help="Path to model checkpoint."
    )
    eval_parser.add_argument(
        "--dataset", type=str, default="wikitext-2",
        help="Dataset name (currently only wikitext-2 supported, default: wikitext-2)."
    )
    eval_parser.add_argument(
        "--output", type=str, default="metrics.json",
        help="Path to save metrics JSON (default: metrics.json)."
    )
    eval_parser.add_argument(
        "--device", type=str, default="auto",
        help="Inference device: auto|cuda|cpu."
    )
    eval_parser.add_argument(
        "--batch-size", type=int, default=2,
        help="Evaluation batch size (default: 2)."
    )
    eval_parser.add_argument(
        "--by-frequency", action="store_true",
        help="Run frequency-binned evaluation."
    )
    eval_parser.add_argument(
        "--baseline", action="store_true",
        help="Also evaluate baseline GPT-2."
    )

    # export
    export_parser = subparsers.add_parser(
        "export", help="Export model for deployment (TorchScript/ONNX/state_dict)."
    )
    export_parser.add_argument(
        "--model", "--checkpoint", dest="checkpoint", type=str, required=True,
        help="Path to model checkpoint."
    )
    export_parser.add_argument(
        "--format", type=str, choices=["torchscript", "onnx", "state_dict", "full"],
        default="torchscript",
        help="Export format (default: torchscript)."
    )
    export_parser.add_argument(
        "--output", type=str, required=True,
        help="Output file path."
    )
    export_parser.add_argument(
        "--device", type=str, default="auto",
        help="Device for loading model."
    )
    export_parser.add_argument(
        "--example-text", type=str, default="Hello world",
        help="Example input for tracing (default: 'Hello world')."
    )

    return parser


# ============================================================================
# Config Loader
# ============================================================================

def _load_config(args) -> LambdaFlowConfig:
    """从命令行参数加载配置。"""
    if args.config:
        path = Path(args.config)
        if path.suffix.lower() in (".yaml", ".yml"):
            return LambdaFlowConfig.from_yaml(str(path))
        else:
            return LambdaFlowConfig.from_json(str(path))
    return LambdaFlowConfig()


# ============================================================================
# Command Handlers
# ============================================================================

def cmd_detect(args) -> int:
    """单条文本检测。"""
    inference = LambdaFlowInference(args.checkpoint, device=args.device)
    result = inference.detect(args.input, max_length=args.max_length)

    print(f"文本: {result['text']}")
    print(f"整体不确定性: {result['uncertainty_score']:.4f}")
    print(f"OOD 判定: {result['ood_verdict']}")
    print(f"幻觉风险: {result['hallucination_risk']}")
    print(f"困惑度 PPL: {result['ppl']:.2f}")
    print(f"逐 token g_diag (前10): {result['per_token_g_diag'][:10]}")
    print(f"层 g_diag 均值: {[f'{v:.4f}' for v in result['layer_g_diag_means']]}")
    print(f"累积自由能: {result['cumulative_free_energy']:.4f}")
    print(f"自由能峰值: {result['fe_peak']:.4f}")
    print(f"语义一致性: {result['semantic_score']:.4f}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"结果已保存至 {args.output}")

    return 0


def cmd_batch_detect(args) -> int:
    """批量文本检测。"""
    inference = LambdaFlowInference(args.checkpoint, device=args.device)

    with open(args.input_file, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    print(f"加载 {len(texts)} 条文本，开始检测...")
    results = inference.batch_detect(
        texts, batch_size=args.batch_size, max_length=args.max_length
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"批量检测完成，结果已保存至 {args.output}")
    return 0


def cmd_train(args) -> int:
    """训练模型。"""
    config = _load_config(args)

    # 命令行参数覆盖配置
    config.lambda_scale = args.lambda_scale
    config.use_cgl = args.use_cgl
    config.num_steps = args.num_steps
    config.batch_size = args.batch_size
    config.device = args.device
    config.lr = args.lr
    config.use_fp16 = args.use_fp16
    config.eval_interval = args.eval_interval

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_dir = str(output_dir)

    if args.protocol:
        run_experiment_protocol(config.to_gpt2_config(), device=config.device)
    else:
        save_path = output_dir / config.get_checkpoint_path(config.lambda_scale)
        train_mvp(
            config.to_gpt2_config(),
            lambda_scale=config.lambda_scale,
            use_cgl=config.use_cgl,
            num_steps=config.num_steps,
            batch_size=config.batch_size,
            device=config.device,
            lr=config.lr,
            use_fp16=config.use_fp16,
            save_path=str(save_path),
            eval_interval=config.eval_interval,
        )
    return 0


def cmd_eval(args) -> int:
    """评估模型。"""
    inference = LambdaFlowInference(args.checkpoint, device=args.device)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    val_ds = WikiText2Dataset(tokenizer, max_length=256, split="validation")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    metrics = {
        "model": args.checkpoint,
        "dataset": args.dataset,
        "device": str(inference.device),
        "lambda_scale": inference.lambda_scale,
    }

    ppl, loss = evaluate_perplexity(inference.model, val_loader, inference.device)
    metrics["ppl"] = ppl
    metrics["loss"] = loss
    print(f"PPL={ppl:.2f}, Loss={loss:.4f}")

    if args.by_frequency:
        ppls, counts, names, total = evaluate_perplexity_by_frequency(
            inference.model, val_loader, tokenizer, inference.device
        )
        metrics["frequency_binned"] = {
            "total_eligible": total,
            "bins": [
                {"name": n, "ppl": p, "count": c}
                for n, p, c in zip(names, ppls, counts)
            ],
        }
        print(f"Total eligible types: {total}")
        for name, ppl_val, count in zip(names, ppls, counts):
            print(f"  {name}: PPL={ppl_val:.2f}, n_tokens={count}")

    if args.baseline:
        bppl, bloss = evaluate_baseline_gpt2(val_loader, inference.device)
        metrics["baseline_gpt2"] = {"ppl": bppl, "loss": bloss}
        print(f"Baseline GPT-2: PPL={bppl:.2f}, Loss={bloss:.4f}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to {args.output}")
    return 0


def cmd_export(args) -> int:
    """导出模型。"""
    inference = LambdaFlowInference(args.checkpoint, device=args.device)
    model = inference.model
    model.eval()

    example_input = inference._encode(args.example_text)  # [1, S]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "torchscript":
        # torch.jit.trace 对返回 dict 的模型支持有限，包装为只返回 logits
        class TracedWrapper(torch.nn.Module):
            def __init__(self, wrapped: torch.nn.Module):
                super().__init__()
                self.wrapped = wrapped

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                out = self.wrapped(input_ids)
                return out["logits"]

        wrapped = TracedWrapper(model)
        traced = torch.jit.trace(wrapped, example_input)
        torch.jit.save(traced, str(output_path))
        print(f"TorchScript model saved to {output_path}")

    elif args.format == "onnx":
        try:
            class ONNXWrapper(torch.nn.Module):
                def __init__(self, wrapped: torch.nn.Module):
                    super().__init__()
                    self.wrapped = wrapped

                def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                    out = self.wrapped(input_ids)
                    return out["logits"]

            wrapped = ONNXWrapper(model)
            torch.onnx.export(
                wrapped,
                example_input,
                str(output_path),
                input_names=["input_ids"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch_size", 1: "sequence"}},
                opset_version=14,
            )
            print(f"ONNX model saved to {output_path}")
        except Exception as e:
            print(f"ONNX export failed: {e}")
            return 1

    elif args.format == "state_dict":
        torch.save(model.state_dict(), output_path)
        print(f"State dict saved to {output_path}")

    elif args.format == "full":
        torch.save(model, output_path)
        print(f"Full model saved to {output_path}")

    return 0


# ============================================================================
# Entry Point
# ============================================================================

def main(argv=None) -> int:
    """CLI 主入口。"""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "detect":
        return cmd_detect(args)
    elif args.command == "batch-detect":
        return cmd_batch_detect(args)
    elif args.command == "train":
        return cmd_train(args)
    elif args.command == "eval":
        return cmd_eval(args)
    elif args.command == "export":
        return cmd_export(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
