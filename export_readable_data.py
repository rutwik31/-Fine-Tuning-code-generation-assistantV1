"""
Export dataset in human-readable format (text, not tokens)
"""
from datasets import load_from_disk
from transformers import AutoTokenizer
from config import config
import pandas as pd

def export_readable_csv():
    print("=" * 80)
    print("📊 EXPORTING READABLE DATASET TO CSV")
    print("=" * 80)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model.model_name)
    
    # Load dataset
    train_dataset = load_from_disk("./data/train")
    
    # Decode tokens back to text
    print("\n🔤 Decoding tokens to text...")
    texts = []
    for i in range(len(train_dataset)):
        text = tokenizer.decode(train_dataset[i]['input_ids'], skip_special_tokens=True)
        texts.append(text)
    
    # Create DataFrame
    df = pd.DataFrame({'text': texts})
    
    # Save to CSV
    output_file = "./data/readable_train_data.csv"
    df.to_csv(output_file, index=False)
    
    print(f"✅ Exported to: {output_file}")
    print(f"   Rows: {len(df)}")
    print("\n📄 Preview (first 2 rows):")
    print("=" * 80)
    print(df.iloc[0]['text'][:400])
    print("\n" + "─" * 80 + "\n")
    print(df.iloc[1]['text'][:400])
    print("=" * 80)
    print(f"\n✅ You can now open '{output_file}' in Excel or any text editor!")

if __name__ == "__main__":
    export_readable_csv()
