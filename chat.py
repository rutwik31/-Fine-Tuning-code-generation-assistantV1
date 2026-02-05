"""
Interactive Terminal Interface for Code Generation
Run once and keep generating code!
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import config
import sys

def load_model():
    """Load the fine-tuned model"""
    print("🤖 Loading your fine-tuned model...")
    print("   (This takes a moment, but only happens once!)")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name,
        device_map=None,
        trust_remote_code=config.model.trust_remote_code,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    base_model = base_model.to(device)
    
    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, "./output/final_model")
    model.eval()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("./output/final_model")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✅ Model loaded on {device.upper()}!")
    return model, tokenizer, device

def generate_code(model, tokenizer, task, device):
    """Generate code from task description"""
    prompt = f"""### Instruction:
Write a Python function for the following task:
{task}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response
    if "### Response:" in generated:
        code = generated.split("### Response:")[1].strip()
    else:
        code = generated
    
    return code

def main():
    """Main interactive loop"""
    print("=" * 70)
    print("🚀 INTERACTIVE CODE GENERATION ASSISTANT")
    print("=" * 70)
    print()
    
    # Load model once
    try:
        model, tokenizer, device = load_model()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("   Make sure training completed successfully!")
        return
    
    print()
    print("=" * 70)
    print("💡 HOW TO USE:")
    print("   1. Enter your coding task (e.g., 'sort a list of numbers')")
    print("   2. Press Enter to generate code")
    print("   3. Type 'quit' or 'exit' to stop")
    print("   4. Type 'clear' to clear screen")
    print("=" * 70)
    print()
    
    # Interactive loop
    while True:
        try:
            # Get user input
            print("💭 What code do you need? (or 'quit' to exit)")
            task = input("➤ ").strip()
            
            # Check for exit commands
            if task.lower() in ['quit', 'exit', 'q', 'bye']:
                print("\n👋 Goodbye! Thanks for using the code generator!")
                break
            
            # Check for clear command
            if task.lower() == 'clear':
                import os
                os.system('cls' if os.name == 'nt' else 'clear')
                continue
            
            # Skip empty input
            if not task:
                continue
            
            # Generate code
            print("\n🤖 Generating code...\n")
            print("─" * 70)
            
            code = generate_code(model, tokenizer, task, device)
            
            # Clean up output - show first meaningful block
            lines = code.split('\n')
            output_lines = []
            for i, line in enumerate(lines):
                output_lines.append(line)
                # Stop at reasonable point (empty line after code block)
                if i > 5 and line.strip() == '' and output_lines:
                    # Check if we have a complete function
                    code_content = '\n'.join(output_lines)
                    if 'def ' in code_content and ':' in code_content:
                        break
                if len(output_lines) >= 20:  # Max 20 lines
                    break
            
            print('\n'.join(output_lines))
            print("─" * 70)
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted! Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            continue

if __name__ == "__main__":
    main()
