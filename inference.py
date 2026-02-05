"""
Inference script to test the fine-tuned code generation model
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import config

def load_finetuned_model(model_path="./output/final_model"):
    """Load the fine-tuned model"""
    print(f"🤖 Loading fine-tuned model from {model_path}...")
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device.upper()}")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name,
        device_map=None,  # Don't use auto device mapping
        trust_remote_code=config.model.trust_remote_code,
        torch_dtype=torch.float32,  # Use float32 for CPU
        low_cpu_mem_usage=True,
    )
    
    # Move to device
    base_model = base_model.to(device)
    
    # Load LoRA weights
    try:
        model = PeftModel.from_pretrained(base_model, model_path)
        print("✅ Fine-tuned model loaded (with LoRA adapters)")
    except Exception as e:
        print(f"⚠️  Could not load LoRA adapters: {e}")
        print("   Using base model instead")
        model = base_model
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    
    return model, tokenizer

def generate_code(model, tokenizer, instruction, max_new_tokens=200, temperature=0.7):
    """Generate code based on instruction"""
    # Format prompt
    prompt = f"""### Instruction:
Write a Python function for the following task:
{instruction}

### Response:
"""
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response part
    if "### Response:" in generated_text:
        response = generated_text.split("### Response:")[1].strip()
    else:
        response = generated_text
    
    return response

def interactive_mode(model, tokenizer):
    """Interactive mode for testing"""
    print("\n" + "=" * 60)
    print("🎮 INTERACTIVE CODE GENERATION MODE")
    print("=" * 60)
    print("Enter your code task description (or 'quit' to exit)")
    print("=" * 60)
    
    while True:
        print("\n💡 Task:")
        instruction = input("> ")
        
        if instruction.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not instruction.strip():
            continue
        
        print("\n🤖 Generating code...")
        print("-" * 60)
        
        code = generate_code(model, tokenizer, instruction)
        print(code)
        print("-" * 60)

def demo_examples(model, tokenizer):
    """Run demo with predefined examples"""
    examples = [
        "Calculate the factorial of a number using recursion",
        "Check if a string is a valid email address",
        "Find all prime numbers up to n using Sieve of Eratosthenes",
        "Implement binary search on a sorted list",
        "Count the frequency of words in a text",
    ]
    
    print("\n" + "=" * 60)
    print("📝 DEMO: TESTING WITH SAMPLE TASKS")
    print("=" * 60)
    
    for i, example in enumerate(examples, 1):
        print(f"\n[{i}/{len(examples)}] Task: {example}")
        print("-" * 60)
        
        code = generate_code(model, tokenizer, example)
        print(code)
        print("-" * 60)
        
        if i < len(examples):
            input("\nPress Enter for next example...")

def main():
    """Main inference function"""
    print("=" * 60)
    print("🚀 CODE GENERATION MODEL - INFERENCE")
    print("=" * 60)
    
    # Load model
    model, tokenizer = load_finetuned_model()
    
    # Choose mode
    print("\nSelect mode:")
    print("1. Run demo examples")
    print("2. Interactive mode")
    print("3. Both")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        demo_examples(model, tokenizer)
    elif choice == "2":
        interactive_mode(model, tokenizer)
    elif choice == "3":
        demo_examples(model, tokenizer)
        interactive_mode(model, tokenizer)
    else:
        print("Invalid choice. Running interactive mode...")
        interactive_mode(model, tokenizer)

if __name__ == "__main__":
    main()
