"""
Fine-tuning script for code generation model using LoRA/QLoRA
"""
import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_from_disk
from config import config
import random
import numpy as np

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer():
    """Load model and tokenizer with quantization"""
    print(f"\n🤖 Loading model: {config.model.model_name}")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("   ⚠️ No GPU detected - using CPU (this will be slower)")
        if config.model.use_4bit:
            print("   ⚠️ 4-bit quantization disabled (not supported on CPU)")
            config.model.use_4bit = False
    
    # Load tokenizer first
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name,
        trust_remote_code=config.model.trust_remote_code
    )
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load and modify config to include pad_token_id
    model_config = AutoConfig.from_pretrained(
        config.model.model_name,
        trust_remote_code=config.model.trust_remote_code
    )
    model_config.pad_token_id = tokenizer.pad_token_id
    
    # Configure 4-bit quantization for memory efficiency (GPU only)
    bnb_config = None
    if config.model.use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        print("   Using 4-bit quantization (QLoRA)")
    
    # Set dtype
    model_dtype = torch.float32  # CPU default
    if torch.cuda.is_available():
        model_dtype = torch.float16 if config.model.use_4bit else torch.float32
    
    # Load model with modified config
    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name,
        config=model_config,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=config.model.trust_remote_code,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    
    print(f"✅ Model loaded successfully!")
    print(f"   Parameters: {model.num_parameters() / 1e9:.2f}B")
    print(f"   Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    return model, tokenizer

def setup_lora(model):
    """Setup LoRA for parameter-efficient fine-tuning"""
    print(f"\n🔧 Setting up LoRA...")
    
    # Prepare model for k-bit training (only needed for quantized models)
    if config.model.use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    # Auto-detect target modules for CodeGen and other models
    target_modules = None
    if "codegen" in config.model.model_name.lower():
        # CodeGen uses different module names
        target_modules = ["qkv_proj", "out_proj"]
    else:
        # Default targets for transformer models
        target_modules = ["q_proj", "k_proj", "v_proj", "dense"]
    
    print(f"   Target modules: {target_modules}")
    
    # LoRA configuration
    lora_config = LoraConfig(
        r=config.training.lora_r,
        lora_alpha=config.training.lora_alpha,
        target_modules=target_modules,
        lora_dropout=config.training.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"✅ LoRA configured!")
    print(f"   Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"   Total params: {total_params:,}")
    
    return model

def train():
    """Main training function"""
    print("=" * 60)
    print("🚀 STARTING FINE-TUNING")
    print("=" * 60)
    
    # Set seed
    set_seed(config.seed)
    
    # Load datasets
    print("\n📂 Loading datasets...")
    try:
        train_dataset = load_from_disk("./data/train")
        val_dataset = load_from_disk("./data/val")
        print(f"✅ Datasets loaded!")
        print(f"   Train size: {len(train_dataset)}")
        print(f"   Val size: {len(val_dataset)}")
    except:
        print("❌ Error: Datasets not found!")
        print("   Please run data_preparation.py first")
        return
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # Setup LoRA
    model = setup_lora(model)
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # We're doing causal LM, not masked LM
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_epochs,
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        warmup_steps=config.training.warmup_steps,
        max_grad_norm=config.training.max_grad_norm,
        weight_decay=config.training.weight_decay,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        eval_steps=config.training.eval_steps,
        eval_strategy="steps",  # Fixed from evaluation_strategy
        save_strategy="steps",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),  # Only use FP16 on GPU
        optim="adamw_torch",
        report_to="tensorboard",
        logging_dir=f"{config.training.output_dir}/logs",
        save_total_limit=3,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Start training
    print("\n🏋️ Starting training...")
    print(f"   Epochs: {config.training.num_epochs}")
    print(f"   Batch size: {config.training.batch_size}")
    print(f"   Learning rate: {config.training.learning_rate}")
    print("=" * 60)
    
    trainer.train()
    
    # Save final model
    print("\n💾 Saving final model...")
    trainer.save_model(f"{config.training.output_dir}/final_model")
    tokenizer.save_pretrained(f"{config.training.output_dir}/final_model")
    
    print("\n✅ Training complete!")
    print(f"   Model saved to: {config.training.output_dir}/final_model")
    print("   Next step: run inference.py to test your model")

if __name__ == "__main__":
    train()
