#!/usr/bin/env python3
"""QLoRA fine-tune of Qwen3-14B on the clean training set (same settings as Table XV of the paper). Needs unsloth + trl on the GPU.
  python train_clean_adapter.py --data ~/train_clean --out ~/qwen_dbp_v4_clean
"""
import argparse, json, os, hashlib
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base", default="unsloth/Qwen3-14B-unsloth-bnb-4bit"); ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--seed", type=int, default=3407)
a = ap.parse_args()
import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
MAXLEN = 2048
model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=MAXLEN, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(model, r=32, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing="unsloth", random_state=a.seed)
ds = load_dataset("json", data_files={"train": os.path.join(a.data, "train_data.jsonl"), "val": os.path.join(a.data, "val_data.jsonl")})
ds = ds.map(lambda b: {"text": [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]}, batched=True)
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["val"], args=SFTConfig(
    dataset_text_field="text", max_seq_length=MAXLEN, packing=False, per_device_train_batch_size=2, gradient_accumulation_steps=4,
    num_train_epochs=a.epochs, learning_rate=2e-4, warmup_steps=20, lr_scheduler_type="linear", optim="adamw_8bit", weight_decay=0.01,
    logging_steps=10, eval_strategy="steps", eval_steps=200, per_device_eval_batch_size=2, bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(), seed=a.seed, output_dir=os.path.join(a.out, "trainer"), save_strategy="no", report_to="none"))
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
trainer.train()
ad = os.path.join(a.out, "adapter"); model.save_pretrained(ad); tok.save_pretrained(ad)
json.dump(trainer.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"))
st = trainer.state
rep = {"global_step": st.global_step, "epoch": st.epoch, "train_examples": len(ds["train"]), "val_examples": len(ds["val"]), "base": a.base, "seed": a.seed,
       "adapter_sha256": hashlib.sha256(open(os.path.join(ad, "adapter_model.safetensors"), "rb").read()).hexdigest()}
json.dump(rep, open(os.path.join(a.out, "train_run.json"), "w"), indent=1); print(rep)
