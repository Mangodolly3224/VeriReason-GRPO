import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from src.verifiers.math_verifier import format_reward_func, correctness_reward_func

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "outputs/grpo-smoke-test"

SYSTEM_PROMPT = (
    "Respond in the following exact format:\n"
    "<reasoning>\nStep-by-step reasoning here.\n</reasoning>\n"
    "<answer>\nFinal numeric answer only.\n</answer>"
)

def extract_gsm8k_answer(text: str) -> str:
    return text.split("####")[1].strip() if "####" in text else text.strip()

def load_gsm8k_smoke(n_samples: int = 50):
    ds = load_dataset("openai/gsm8k", "main", split=f"train[:{n_samples}]")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    def format_example(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "answer": extract_gsm8k_answer(example["answer"])}
    return ds.map(format_example, remove_columns=ds.column_names)

def main():
    dataset = load_gsm8k_smoke(n_samples=50)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    training_args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_completion_length=256,
        max_steps=20,
        logging_steps=1,
        save_steps=20,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=MODEL_NAME,
        reward_funcs=[format_reward_func, correctness_reward_func],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"Smoke test complete. Adapter saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
