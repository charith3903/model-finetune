import utils.http_session
import utils.transport
import utils.session
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from peft.tuners.lora import LoraLayer
import json
from pathlib import Path
from typing import Optional, Dict, List
import logging
import wandb
from functools import partial
import gc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedTrainingConfig:
    def __init__(self):
        self.model_name = "Bytes512/Queen"
        self.output_dir = "./queen_finetuned"
        self.dataset_path = "your_dataset.json" # methenta dataset eke link eka one .jason walata convert karagannone 
        
        self.lora_r = 128
        self.lora_alpha = 256
        self.lora_dropout = 0.1
        self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        
        self.batch_size = 4
        self.gradient_accumulation_steps = 8
        self.learning_rate = 1.5e-4
        self.num_epochs = 5
        self.max_seq_length = 4096
        self.warmup_ratio = 0.1
        
        self.weight_decay = 0.01
        self.max_grad_norm = 1.0
        self.adam_epsilon = 1e-8
        self.adam_beta1 = 0.9
        self.adam_beta2 = 0.999
        
        self.fp16 = True
        self.gradient_checkpointing = True
        self.use_flash_attention = True
        self.deepspeed_config = None
        
        self.seed = 42
        self.logging_steps = 5
        self.eval_steps = 50
        self.save_steps = 100
        self.save_total_limit = 3
        self.report_to = ["wandb"]

class CustomDataCollator(DataCollatorForLanguageModeling):
    def __call__(self, examples):
        batch = super().__call__(examples)
        batch["attention_mask"] = batch["attention_mask"].to(torch.float32)
        return batch

def load_data(dataset_path: str, config: AdvancedTrainingConfig) -> DatasetDict:
    if dataset_path.endswith('.json'):
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        texts = [item["text"] if isinstance(item, dict) else item for item in data]
        dataset = Dataset.from_dict({"text": texts})
    else:
        dataset = load_dataset('csv', data_files=dataset_path)['train']
    
    split = dataset.train_test_split(test_size=0.05, seed=config.seed)
    return DatasetDict({'train': split['train'], 'validation': split['test']})

def tokenize_data(examples: Dict, tokenizer, config: AdvancedTrainingConfig) -> Dict:
    result = tokenizer(
        examples["text"],
        max_length=config.max_seq_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,
    )
    result["labels"] = result["input_ids"].copy()
    return result

def setup_model_and_tokenizer(config: AdvancedTrainingConfig):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_use_nested_quantization=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        attn_implementation="flash_attention_2" if config.use_flash_attention else "eager",
    )
    
    model = prepare_model_for_kbit_training(model)
    
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    return model, tokenizer

def apply_lora(model, config: AdvancedTrainingConfig):
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        modules_to_save=["embed_tokens", "norm"],
    )
    
    model = get_peft_model(model, lora_config)
    
    for name, param in model.named_parameters():
        if "lora" in name or "embed_tokens" in name or "norm" in name:
            param.requires_grad = True
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {trainable:,} / Total: {total:,} ({trainable/total*100:.2f}%)")
    
    return model

class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs)
        loss = outputs.loss
        
        if hasattr(model, "module"):
            if hasattr(model.module, "get_loss_scale"):
                loss = loss * model.module.get_loss_scale()
        
        return (loss, outputs) if return_outputs else loss
    
    def _save(self, output_dir: Optional[str] = None, state_dict=None, **kwargs):
        super()._save(output_dir, state_dict, **kwargs)
        gc.collect()
        torch.cuda.empty_cache()

def main():
    config = AdvancedTrainingConfig()
    
    logger.info("Loading model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(config)
    
    logger.info("Applying LoRA...")
    model = apply_lora(model, config)
    
    logger.info("Loading and processing data...")
    datasets = load_data(config.dataset_path, config)
    
    tokenize_fn = partial(tokenize_data, tokenizer=tokenizer, config=config)
    tokenized_datasets = datasets.map(
        tokenize_fn,
        batched=True,
        remove_columns=datasets["train"].column_names,
        num_proc=4,
    )
    
    total_steps = (len(tokenized_datasets["train"]) // (config.batch_size * config.gradient_accumulation_steps)) * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        warmup_steps=warmup_steps,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        fp16=config.fp16,
        logging_steps=config.logging_steps,
        evaluation_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="paged_adamw_32bit",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        report_to=config.report_to,
        push_to_hub=False,
        seed=config.seed,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        lr_scheduler_type="cosine",
        adam_epsilon=config.adam_epsilon,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
    )
    
    data_collator = CustomDataCollator(tokenizer=tokenizer, mlm=False)
    
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
    )
    
    logger.info("Starting training...")
    trainer.train()
    
    logger.info(f"Saving model to {config.output_dir}")
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    logger.info("Training complete!")

def generate(prompt: str, model_path: str = "./queen_finetuned", max_length: int = 512):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation="flash_attention_2",
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            do_sample=True,
            repetition_penalty=1.2,
            num_beams=1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    main()
