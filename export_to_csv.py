"""
Export training data to CSV format for inspection
"""
import pandas as pd
from datasets import load_from_disk, load_dataset
from config import config
import os

def export_raw_dataset_to_csv():
    """Export raw dataset before tokenization"""
    print("📥 Downloading raw dataset...")
    
    try:
        # Download dataset
        dataset = load_dataset(
            config.data.dataset_name,
            config.data.dataset_config,
            split="train"
        )
        
        # Take first 1000 samples for preview
        preview_data = dataset.select(range(min(1000, len(dataset))))
        
        # Convert to pandas DataFrame
        df = pd.DataFrame(preview_data)
        
        # Save to CSV
        os.makedirs("./data", exist_ok=True)
        csv_path = "./data/raw_dataset_preview.csv"
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Raw dataset exported to: {csv_path}")
        print(f"   Rows: {len(df)}")
        print(f"   Columns: {list(df.columns)}")
        
        # Show first few rows
        print("\n📄 Preview (first 3 rows):")
        print("=" * 80)
        for i in range(min(3, len(df))):
            print(f"\nRow {i+1}:")
            print(f"Documentation: {df.iloc[i]['func_documentation_string'][:100]}...")
            print(f"Code: {df.iloc[i]['func_code_string'][:100]}...")
            print("-" * 80)
        
        return csv_path
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def export_formatted_dataset_to_csv():
    """Export formatted training data (after preparation)"""
    print("\n📥 Loading formatted dataset...")
    
    try:
        # Load from disk
        train_dataset = load_from_disk("./data/train")
        
        # Convert to pandas
        df = pd.DataFrame(train_dataset)
        
        # Save to CSV
        csv_path = "./data/formatted_train_data.csv"
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Formatted dataset exported to: {csv_path}")
        print(f"   Rows: {len(df)}")
        
        # Show sample
        print("\n📄 Sample formatted text:")
        print("=" * 80)
        if 'text' in df.columns:
            print(df.iloc[0]['text'][:500])
        print("=" * 80)
        
        return csv_path
        
    except Exception as e:
        print(f"⚠️  Formatted data not found. Run data_preparation.py first.")
        print(f"   Error: {e}")
        return None

def main():
    """Export datasets to CSV"""
    print("=" * 80)
    print("📊 EXPORT DATASETS TO CSV")
    print("=" * 80)
    
    print("\nWhat would you like to export?")
    print("1. Raw dataset (before processing)")
    print("2. Formatted dataset (after data_preparation.py)")
    print("3. Both")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        export_raw_dataset_to_csv()
    elif choice == "2":
        export_formatted_dataset_to_csv()
    elif choice == "3":
        export_raw_dataset_to_csv()
        export_formatted_dataset_to_csv()
    else:
        print("Invalid choice. Exporting raw dataset...")
        export_raw_dataset_to_csv()
    
    print("\n✅ Export complete!")
    print("   Check the ./data/ folder for CSV files")

if __name__ == "__main__":
    main()
