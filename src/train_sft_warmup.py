import argparse
import os

from src.prompts import (
    SYSTEM_PROMPT,
    build_xml_completion,
    format_chat_prompt,
    parse_gsm8k_solution,
)


def main():
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    parser = argparse.ArgumentParser(description="XML format SFT warmup on GSM8K")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--output-dir", default="outputs/sft-warmup")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_tok = tokenizer.eos_token or ""

    raw_ds = load_dataset("openai/gsm8k", "main", split=f"train[:{args.n_samples}]")

    def to_xml_pair(ex):
        reasoning, final_ans = parse_gsm8k_solution(ex["answer"])
        prompt = format_chat_prompt(tokenizer, ex["question"], SYSTEM_PROMPT)
        completion = build_xml_completion(reasoning, final_ans, eos_token=eos_tok)
        return {"prompt": prompt, "completion": completion}

    dataset = raw_ds.map(to_xml_pair, remove_columns=raw_ds.column_names)
    print("Sample completion:\n" + dataset[0]["completion"])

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

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        completion_only_loss=True,
        fp16=torch.cuda.is_available(),
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=args.model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"SFT warmup complete. Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
