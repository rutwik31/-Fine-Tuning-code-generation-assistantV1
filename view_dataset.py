"""
Quick script to view dataset samples
"""
from datasets import load_from_disk
from transformers import AutoTokenizer
from config import config

def view_dataset():
    print("=" * 80)
    print("📊 DATASET VIEWER")
    print("=" * 80)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model.model_name)
    
    # Load dataset
    train_dataset = load_from_disk("./data/train")
    val_dataset = load_from_disk("./data/val")
    
    print(f"\n✅ Dataset loaded!")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Show samples
    print("\n" + "=" * 80)
    print("📄 SAMPLE TRAINING DATA (First 5 examples)")
    print("=" * 80)
    
    for i in range(min(5, len(train_dataset))):
        # Decode the tokens back to text
        text = tokenizer.decode(train_dataset[i]['input_ids'], skip_special_tokens=True)
        
        print(f"\n{'─' * 80}")
        print(f"Sample {i+1}:")
        print('─' * 80)
        print(text)
    
    print("\n" + "=" * 80)
    print(f"✅ Total: {len(train_dataset)} training samples, {len(val_dataset)} validation samples")
    print("=" * 80)

if __name__ == "__main__":
    view_dataset()
