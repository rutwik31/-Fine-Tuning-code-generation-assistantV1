"""
Evaluation script to assess model performance
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import config
import time

def load_model(model_path="./output/final_model"):
    """Load the fine-tuned model"""
    print("🤖 Loading model...")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name,
        device_map="auto",
        trust_remote_code=config.model.trust_remote_code,
        torch_dtype=torch.float16,
    )
    
    try:
        model = PeftModel.from_pretrained(base_model, model_path)
    except:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=config.model.trust_remote_code,
            torch_dtype=torch.float16,
        )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.eval()
    return model, tokenizer

def generate_code(model, tokenizer, instruction):
    """Generate code"""
    prompt = f"""### Instruction:
Write a Python function for the following task:
{instruction}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    generation_time = time.time() - start_time
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "### Response:" in generated_text:
        response = generated_text.split("### Response:")[1].strip()
    else:
        response = generated_text
    
    return response, generation_time

def evaluate():
    """Run evaluation"""
    print("=" * 60)
    print("📊 MODEL EVALUATION")
    print("=" * 60)
    
    # Load model
    model, tokenizer = load_model()
    
    # Test cases
    test_cases = [
        "Calculate the factorial of a number",
        "Check if a number is prime",
        "Reverse a string",
        "Find the maximum element in a list",
        "Sort a list of integers",
    ]
    
    total_time = 0
    
    print("\n📝 Generating code for test cases...\n")
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {test_case}")
        print("-" * 60)
        
        code, gen_time = generate_code(model, tokenizer, test_case)
        total_time += gen_time
        
        print(code[:300])
        if len(code) > 300:
            print("...")
        print(f"\n⏱️  Generation time: {gen_time:.2f}s")
        print("-" * 60)
        print()
    
    # Summary
    print("=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    print(f"Total test cases: {len(test_cases)}")
    print(f"Average generation time: {total_time/len(test_cases):.2f}s")
    print("=" * 60)

if __name__ == "__main__":
    evaluate()
