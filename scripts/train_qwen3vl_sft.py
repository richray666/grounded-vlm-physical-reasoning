"""
SFT baseline (M0): LoRA fine-tune Qwen3-VL-8B-Instruct on the converted
SDIGLM dataset (output of convert_sdiglm_to_qwen.py, JSONL).

This is the *engineering sanity baseline* — it proves the new Qwen3-VL backbone
trains end-to-end on the ChatML data (LoRA on all attn+MLP layers, assistant-only
loss). It is NOT yet a causal-CoT model; it just reproduces SDIGLM-level behaviour
on the new backbone, and gives the floor every later ablation compares to.

Run on a 4-GPU server — see run_sft.sh. Paths are configured via environment
variables (sanitized for the public repository; the M1 visual-CoT variant only
differs in data path, output dir, batch/accum, and MAX_SEQ_LEN).

Data format (one JSON object per line):
  {"images": ["images/crack_0001.jpg"],
   "messages": [
     {"role": "user",      "content": "<image>请详细描述..."},
     {"role": "assistant", "content": "图中..."},
     ... (optional further user/assistant turns)
   ]}
"""
import json
import os
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from qwen_vl_utils import process_vision_info


# ----------------------------- config -----------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "Qwen/Qwen3-VL-8B-Instruct")
DATA_PATH = os.environ.get("DATA_PATH", "data/sdiglm_qwen_sft.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "checkpoints/qwen3vl_sft_baseline")

# Cap image tokens to keep memory/throughput sane (28x28 patch grid).
# Lower MAX_PIXELS if you ever OOM; raise it if fine detail matters.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28

# LoRA: applied to ALL attention + MLP projections of the language tower
# (unlike SDIGLM, which only touched 2 ChatGLM layers).
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",   # attention
    "gate_proj", "up_proj", "down_proj",       # MLP
]

# Training hyperparameters
NUM_EPOCHS = 3
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 8           # effective batch = 2 * 8 * num_gpus
LEARNING_RATE = 1e-4
WARMUP_RATIO = 0.03
MAX_SEQ_LEN = 2048

IGNORE_INDEX = -100
IMAGE_TAG = "<image>"


# ----------------------------- dataset -----------------------------
class SDIGLMDataset(Dataset):
    """Reads the JSONL and yields raw (images, messages) records."""

    def __init__(self, path: str):
        self.records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def to_qwen_messages(record: dict) -> list[dict]:
    """Convert a {images, messages} record into Qwen3-VL chat format.

    The first user turn carries a literal '<image>' marker (from the converter);
    we replace it with a proper {"type": "image"} content entry pointing at the
    real file path.
    """
    images = list(record.get("images", []))
    img_iter = iter(images)
    out = []
    for msg in record["messages"]:
        role, text = msg["role"], msg["content"]
        if IMAGE_TAG in text:
            content = []
            # one content block per image marker, then the remaining text
            n_imgs = text.count(IMAGE_TAG)
            for _ in range(n_imgs):
                content.append({"type": "image", "image": next(img_iter)})
            stripped = text.replace(IMAGE_TAG, "").strip()
            if stripped:
                content.append({"type": "text", "text": stripped})
            out.append({"role": role, "content": content})
        else:
            out.append({"role": role, "content": [{"type": "text", "text": text}]})
    return out


# ----------------------------- collator -----------------------------
def find_subsequence(haystack: list[int], needle: list[int], start: int = 0) -> int:
    """Return the index of the first occurrence of `needle` in `haystack` at/after
    `start`, or -1. Used to locate assistant-response spans for loss masking."""
    if not needle:
        return -1
    n, m = len(haystack), len(needle)
    for i in range(start, n - m + 1):
        if haystack[i:i + m] == needle:
            return i
    return -1


@dataclass
class SFTCollator:
    processor: Any
    assistant_header_ids: list[int]
    im_end_id: int
    max_seq_len: int = MAX_SEQ_LEN

    def __call__(self, batch: list[dict]) -> dict:
        conversations = [to_qwen_messages(r) for r in batch]

        texts = [
            self.processor.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=False
            )
            for conv in conversations
        ]
        image_inputs, _ = process_vision_info(conversations)

        model_inputs = self.processor(
            text=texts,
            images=image_inputs,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

        # Build labels: start all-masked, then unmask only assistant responses.
        labels = torch.full_like(model_inputs["input_ids"], IGNORE_INDEX)
        for row in range(model_inputs["input_ids"].size(0)):
            ids = model_inputs["input_ids"][row].tolist()
            cursor = 0
            while True:
                h = find_subsequence(ids, self.assistant_header_ids, cursor)
                if h == -1:
                    break
                resp_start = h + len(self.assistant_header_ids)
                # response runs up to and including the next <|im_end|>
                end = resp_start
                while end < len(ids) and ids[end] != self.im_end_id:
                    end += 1
                end = min(end, len(ids) - 1)
                labels[row, resp_start:end + 1] = model_inputs["input_ids"][row, resp_start:end + 1]
                cursor = end + 1

        model_inputs["labels"] = labels
        return model_inputs


# ----------------------------- main -----------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    tokenizer = processor.tokenizer

    assistant_header_ids = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()  # required for grad ckpt + LoRA

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = SDIGLMDataset(DATA_PATH)
    print(f"[data] loaded {len(dataset)} samples from {DATA_PATH}")

    collator = SFTCollator(
        processor=processor,
        assistant_header_ids=assistant_header_ids,
        im_end_id=im_end_id,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=4,
        remove_unused_columns=False,   # keep pixel_values / image_grid_thw
        report_to="none",
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)          # saves LoRA adapter
    processor.save_pretrained(OUTPUT_DIR)
    print(f"[done] adapter saved -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
