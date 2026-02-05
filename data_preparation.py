"""
Data preparation script for code generation fine-tuning
Downloads and prepares the dataset
"""
import os
from datasets import load_dataset
from transformers import AutoTokenizer
import pandas as pd
from config import config
import random

def download_dataset():
    """Download the code generation dataset"""
    print(f"📥 Downloading dataset: {config.data.dataset_name}")
    print(f"   Configuration: {config.data.dataset_config}")
    
    try:
        # Load dataset from HuggingFace
        dataset = load_dataset(
            config.data.dataset_name,
            config.data.dataset_config,
            split="train"
        )
        
        print(f"✅ Dataset downloaded successfully!")
        print(f"   Total samples: {len(dataset)}")
        
        return dataset
    
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\n💡 Creating a sample dataset instead...")
        return create_sample_dataset()

def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    from datasets import Dataset
    
    sample_data = {
        "func_documentation_string": [
            "Calculate the factorial of a number",
            "Check if a string is palindrome",
            "Find the maximum element in a list",
            "Reverse a string",
            "Calculate fibonacci number",
            "Sort a list of numbers",
            "Count vowels in a string",
            "Check if number is prime",
            "Convert string to uppercase",
            "Calculate sum of list elements",
        ],
        "func_code_string": [
            "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
            "def is_palindrome(s):\n    return s == s[::-1]",
            "def find_max(lst):\n    return max(lst)",
            "def reverse_string(s):\n    return s[::-1]",
            "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
            "def sort_list(lst):\n    return sorted(lst)",
            "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
            "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
            "def to_uppercase(s):\n    return s.upper()",
            "def sum_list(lst):\n    return sum(lst)",
        ]
    }
    
    # Expand the dataset by repeating it
    expanded_data = {k: v * 100 for k, v in sample_data.items()}
    
    return Dataset.from_dict(expanded_data)

def prepare_dataset(dataset, tokenizer):
    """Prepare and format the dataset for training"""
    print("\n📝 Preparing dataset...")
    
    def format_example(example):
        """Format each example as instruction-response pair"""
        # Create instruction-based format
        instruction = example.get('func_documentation_string', '') or \
                     example.get('func_documentation_tokens', '')
        
        code = example.get('func_code_string', '') or \
               example.get('func_code_tokens', '')
        
        if isinstance(instruction, list):
            instruction = ' '.join(instruction)
        if isinstance(code, list):
            code = ' '.join(code)
        
        # Format as instruction-following task
        text = f"""### Instruction:
Write a Python function for the following task:
{instruction}

### Response:
{code}"""
        
        return {"text": text}
    
    # Format all examples
    formatted_dataset = dataset.map(
        format_example,
        remove_columns=dataset.column_names
    )
    
    # Limit dataset size if specified
    if config.data.max_samples:
        formatted_dataset = formatted_dataset.select(range(min(len(formatted_dataset), config.data.max_samples)))
    
    # Split into train and validation
    train_val_split = formatted_dataset.train_test_split(
        test_size=min(config.data.val_size, len(formatted_dataset) // 10),
        seed=config.seed
    )
    
    train_dataset = train_val_split['train']
    val_dataset = train_val_split['test']
    
    # Limit training size
    if len(train_dataset) > config.data.train_size:
        train_dataset = train_dataset.select(range(config.data.train_size))
    
    print(f"✅ Dataset prepared!")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    return train_dataset, val_dataset

def tokenize_dataset(dataset, tokenizer):
    """Tokenize the dataset"""
    print("\n🔤 Tokenizing dataset...")
    
    def tokenize_function(examples):
        # Tokenize the texts
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.model.max_length,
            padding="max_length",
            return_tensors=None,
        )
        
        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )
    
    print(f"✅ Tokenization complete!")
    
    return tokenized_dataset

def main():
    """Main function to prepare data"""
    print("=" * 60)
    print("🚀 CODE GENERATION DATA PREPARATION")
    print("=" * 60)
    
    # Download dataset
    dataset = download_dataset()
    
    # Load tokenizer
    print(f"\n📚 Loading tokenizer: {config.model.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name,
        trust_remote_code=config.model.trust_remote_code
    )
    
    # Set pad token if not exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare dataset
    train_dataset, val_dataset = prepare_dataset(dataset, tokenizer)
    
    # Save sample
    print("\n📄 Sample training example:")
    print("-" * 60)
    print(train_dataset[0]['text'][:300] + "...")
    print("-" * 60)
    
    # Tokenize
    train_tokenized = tokenize_dataset(train_dataset, tokenizer)
    val_tokenized = tokenize_dataset(val_dataset, tokenizer)
    
    # Save datasets
    os.makedirs("./data", exist_ok=True)
    train_tokenized.save_to_disk("./data/train")
    val_tokenized.save_to_disk("./data/val")
    
    print(f"\n💾 Datasets saved to ./data/")
    print(f"   Train: ./data/train")
    print(f"   Validation: ./data/val")
    print("\n✅ Data preparation complete!")
    print("   Next step: run train.py to start fine-tuning")

if __name__ == "__main__":
    main()
