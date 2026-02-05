"""
Configuration file for the code generation fine-tuning project
"""
import os
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelConfig:
    """Model configuration"""
    # Using small model for CPU training
    model_name: str = "Salesforce/codegen-350M-mono"  # 350M params - fast on CPU!
    # Alternative options (uncomment if you have GPU):
    # "microsoft/phi-2"  # 2.7B params - needs GPU
    # "bigcode/starcoder2-3b"  # 3B params - needs GPU
    
    max_length: int = 256  # Reduced for faster training
    use_4bit: bool = False  # Disabled for CPU
    trust_remote_code: bool = False  # Not needed for codegen
    
@dataclass
class DataConfig:
    """Dataset configuration"""
    # Using CodeSearchNet Python subset - great for code generation
    dataset_name: str = "code_search_net"
    dataset_config: str = "python"
    
    # Alternative datasets you can try:
    # "codeparrot/github-code"
    # "bigcode/the-stack-dedup"
    
    train_size: int = 500  # Reduced for faster training on CPU
    val_size: int = 100     # Number of validation samples
    max_samples: Optional[int] = None  # Limit for testing (None = all data)
    
@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    output_dir: str = "./output"
    num_epochs: int = 2  # Good balance for small model
    learning_rate: float = 5e-5
    batch_size: int = 2  # CPU-friendly
    gradient_accumulation_steps: int = 4  # Effective batch size = 8
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    
    # LoRA Configuration for efficient fine-tuning
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = None
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    
    # Device
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    def __post_init__(self):
        if self.lora_target_modules is None:
            # Default LoRA targets for most transformer models
            self.lora_target_modules = ["q_proj", "k_proj", "v_proj", "dense"]
        os.makedirs(self.output_dir, exist_ok=True)

@dataclass
class Config:
    """Main configuration"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    seed: int = 42
    
# Global config instance
config = Config()
