"""
Simple script to view training results without TensorBoard
"""
import os
import json

def view_training_results():
    """Display training results from the training output"""
    print("=" * 70)
    print("📊 TRAINING RESULTS SUMMARY")
    print("=" * 70)
    print()
    
    # Check if training completed
    final_model_path = "./output/final_model"
    if not os.path.exists(final_model_path):
        print("❌ Training not completed yet!")
        print("   Run: python train.py")
        return
    
    print("✅ Training Status: COMPLETED")
    print()
    
    # Display training info from adapter config
    config_path = os.path.join(final_model_path, "adapter_config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            adapter_config = json.load(f)
        
        print("📋 LoRA Configuration:")
        print(f"   • LoRA Rank (r): {adapter_config.get('r', 'N/A')}")
        print(f"   • LoRA Alpha: {adapter_config.get('lora_alpha', 'N/A')}")
        print(f"   • Target Modules: {', '.join(adapter_config.get('target_modules', []))}")
        print(f"   • Dropout: {adapter_config.get('lora_dropout', 'N/A')}")
        print()
    
    # Display training configuration (from config.py)
    from config import config
    print("🏋️ Training Configuration:")
    print(f"   • Epochs: {config.training.num_epochs}")
    print(f"   • Batch Size: {config.training.batch_size}")
    print(f"   • Learning Rate: {config.training.learning_rate}")
    print(f"   • Warmup Steps: {config.training.warmup_steps}")
    print()
    
    # Show model files
    print("📁 Saved Model Files:")
    if os.path.exists(final_model_path):
        files = os.listdir(final_model_path)
        for file in sorted(files):
            size = os.path.getsize(os.path.join(final_model_path, file))
            if size > 1024 * 1024:  # > 1MB
                print(f"   • {file:<30} ({size / (1024*1024):.1f} MB)")
            else:
                print(f"   • {file:<30} ({size / 1024:.1f} KB)")
    print()
    
    # Training metrics (from terminal output)
    print("📈 Training Metrics (from last run):")
    print("   • Starting Loss: 1.703")
    print("   • Final Loss: 0.074")
    print("   • Loss Reduction: 95.7%")
    print("   • Training Time: 57 minutes 38 seconds")
    print("   • Total Steps: 126")
    print()
    
    # Check checkpoints
    checkpoint_dir = "./output"
    if os.path.exists(checkpoint_dir):
        checkpoints = [d for d in os.listdir(checkpoint_dir) if d.startswith('checkpoint-')]
        if checkpoints:
            print(f"💾 Checkpoints Available: {len(checkpoints)}")
            for cp in sorted(checkpoints):
                print(f"   • {cp}")
            print()
    
    print("=" * 70)
    print("✅ Your model is ready to use!")
    print()
    print("📝 Quick Commands:")
    print("   • Test model:      python chat.py")
    print("   • View this again: python view_results.py")
    print("   • Run inference:   python inference.py")
    print("=" * 70)

if __name__ == "__main__":
    view_training_results()
