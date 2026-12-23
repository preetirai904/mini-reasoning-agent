"""Part 1 - Train a small model to *reason* with RLVR (GRPO), the recipe behind DeepSeek-R1-style models.

How GRPO works, in one paragraph:
for every question the model writes several answers (a "group"). Each answer gets a
verifiable reward (is the final number right? is the format right?). An answer's
*advantage* is how much better it scored than the group's average, so no separate
value network is needed. The model is then nudged toward the above-average answers,
with a KL penalty (beta) keeping it close to the original model.

Run on a free Colab / Kaggle GPU (T4, 16 GB):

    python -m mra.train_grpo --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 250

See notebooks/train_grpo_colab.ipynb for a click-through version.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from mra.data import load_problems, to_grpo_dataset
from mra.rewards import ALL_REWARDS

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def gpu_supports_bf16(compute_capability_major: int) -> bool:
    """Native bfloat16 needs an Ampere-or-newer GPU (compute capability >= 8, e.g. A100, L4).

    torch.cuda.is_bf16_supported() also returns True on older GPUs such as the free Colab T4
    (7.5), where bf16 is only emulated: slow, and some fused kernels reject it outright.
    """
    return compute_capability_major >= 8


def _use_fp32_matmul_fallback() -> None:
    """On pre-Ampere GPUs, stop TRL's chunked log-prob kernel from requesting fp16/bf16 matmuls
    with an fp32 output (unsupported there); it then falls back to plain fp32 matmuls."""
    try:
        import trl.kernels.chunked_logprob as chunked

        if hasattr(chunked, "_MM_OUT_DTYPE"):
            chunked._MM_OUT_DTYPE = False
    except ImportError:
        pass


def build_config(args: argparse.Namespace, has_gpu: bool, bf16_ok: bool):
    from trl import GRPOConfig

    wanted = dict(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        beta=args.beta,
        temperature=0.9,
        logging_steps=1,
        save_steps=args.save_steps or max(args.max_steps // 2, 1),
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        bf16=has_gpu and bf16_ok,
        fp16=has_gpu and not bf16_ok,
        use_cpu=not has_gpu,
        gradient_checkpointing=has_gpu,
        log_completions=False,
        reward_weights=[1.0] * len(ALL_REWARDS),
    )
    # TRL/transformers rename config fields between releases; only pass fields this version knows.
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}
    if "activation_checkpointing" in valid:  # transformers >= 5 renamed gradient_checkpointing
        wanted["activation_checkpointing"] = wanted.pop("gradient_checkpointing")
    return GRPOConfig(**{k: v for k, v in wanted.items() if k in valid})


def latest_checkpoint(output_dir: str) -> str | None:
    """Return the newest checkpoint-N folder in output_dir, or None (used to resume interrupted runs)."""
    ckpts = [d for d in Path(output_dir).glob("checkpoint-*") if d.is_dir() and d.name.split("-")[-1].isdigit()]
    return str(max(ckpts, key=lambda d: int(d.name.split("-")[-1]))) if ckpts else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="GRPO / RLVR reasoning training")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local path")
    p.add_argument("--dataset", default="gsm8k", help="'gsm8k', 'sample' or a .jsonl path")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--output-dir", default="outputs/grpo")
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--num-generations", type=int, default=8, help="answers per question (the GRPO group)")
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty to the reference model")
    p.add_argument("--lora-r", type=int, default=16, help="0 = full fine-tuning instead of LoRA")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-steps", type=int, default=None,
                   help="checkpoint every N steps (default: half the run). Point --output-dir at Google Drive "
                        "and a disconnected Colab run resumes from the last checkpoint when you run it again.")
    args = p.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOTrainer

    has_gpu = torch.cuda.is_available()
    bf16_ok = gpu_supports_bf16(torch.cuda.get_device_capability()[0] if has_gpu else 0)
    if has_gpu and not bf16_ok:
        _use_fp32_matmul_fallback()
    dtype = torch.bfloat16 if bf16_ok else (torch.float16 if has_gpu else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)

    peft_config = None
    if args.lora_r > 0:
        from peft import LoraConfig

        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    train = to_grpo_dataset(load_problems(args.dataset, "train", args.max_samples))
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=ALL_REWARDS,
        args=build_config(args, has_gpu, bf16_ok),
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    resume = latest_checkpoint(args.output_dir)
    if resume:
        print(f"Resuming from {resume}")
    trainer.train(resume_from_checkpoint=resume)

    final_dir = Path(args.output_dir) / "final"
    trained = trainer.model
    if peft_config is not None:  # fold the LoRA weights into the base model -> one plain model folder
        trained = trained.merge_and_unload()
    trained.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    history = [h for h in trainer.state.log_history if "reward" in h]
    (Path(args.output_dir) / "reward_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved trained model to {final_dir}")


if __name__ == "__main__":
    main()
