import argparse
import gc
import os

from src.prompts import SYSTEM_PROMPT, format_chat_prompt, parse_gsm8k_solution
from src.verifiers.math_verifier import (
    correctness_reward_func,
    format_reward_func,
    strict_correctness_reward_func,
)


def _dtype_kwarg(dtype):
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def _maybe_merge_sft(model_name: str, sft_adapter: str, merged_dir: str, tokenizer) -> str:
    if not sft_adapter:
        return model_name

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    print(f"Merging SFT warmup adapter {sft_adapter} into {merged_dir}...")
    base = AutoModelForCausalLM.from_pretrained(model_name, **_dtype_kwarg(torch.float16))
    peft_model = PeftModel.from_pretrained(base, sft_adapter)
    merged = peft_model.merge_and_unload()
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    del merged, peft_model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return merged_dir


def main():
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    parser = argparse.ArgumentParser(description="Week 1 GRPO training on GSM8K")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--sft-adapter", default="")
    parser.add_argument("--merged-dir", default="/content/sft_merged")
    parser.add_argument("--train-offset", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--num-generations", type=int, default=6)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--allow-boxed-fallback", action="store_true")
    parser.add_argument("--resume", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--output-dir", default="outputs/grpo-week1")
    args = parser.parse_args()

    grad_accum = args.grad_accum if args.grad_accum > 0 else args.num_generations
    eff_batch = args.per_device_batch_size * grad_accum
    if eff_batch % args.num_generations != 0:
        raise ValueError(
            f"Effective batch ({eff_batch}) must be divisible by "
            f"num_generations ({args.num_generations})."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_path = _maybe_merge_sft(args.model, args.sft_adapter, args.merged_dir, tokenizer)

    end_idx = args.train_offset + args.n_samples
    raw_ds = load_dataset("openai/gsm8k", "main", split=f"train[{args.train_offset}:{end_idx}]")

    def format_example(ex):
        _, final_ans = parse_gsm8k_solution(ex["answer"])
        prompt = format_chat_prompt(tokenizer, ex["question"], SYSTEM_PROMPT)
        return {"prompt": prompt, "answer": final_ans}

    dataset = raw_ds.map(format_example, remove_columns=raw_ds.column_names)

    use_strict = bool(args.sft_adapter) and not args.allow_boxed_fallback
    cor_fn = strict_correctness_reward_func if use_strict else correctness_reward_func
    print(f"Loaded {len(dataset)} GSM8K rows [{args.train_offset}:{end_idx}]")
    print(f"Model path: {model_path} | Correctness verifier: {cor_fn.__name__}")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        warmup_steps=5,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        beta=args.beta,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model_path,
        reward_funcs=[format_reward_func, cor_fn],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    has_ckpt = any(name.startswith("checkpoint-") for name in os.listdir(args.output_dir))
    if args.resume == "true" and not has_ckpt:
        raise ValueError(f"No checkpoint-* directory found in {args.output_dir}")
    resume_arg = True if (has_ckpt and args.resume in ("auto", "true")) else None
    if resume_arg:
        print(f"Resuming from latest checkpoint in {args.output_dir}")

    trainer.train(resume_from_checkpoint=resume_arg)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"GRPO training complete. Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
