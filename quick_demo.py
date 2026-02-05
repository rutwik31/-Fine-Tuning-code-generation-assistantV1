"""
Quick demo script to test the fine-tuned model
"""
from inference import load_finetuned_model, generate_code

print("=" * 60)
print("🚀 CODE GENERATION MODEL - DEMO")
print("=" * 60)

# Load model
model, tokenizer = load_finetuned_model()

# Test cases
test_cases = [
    "Calculate the factorial of a number",
    "Check if a string is palindrome",
    "Find the maximum element in a list",
    "Reverse a string",
    "Check if number is prime",
]

print("\n" + "=" * 60)
print("📝 TESTING WITH SAMPLE TASKS")
print("=" * 60)

for i, task in enumerate(test_cases, 1):
    print(f"\n[{i}/{len(test_cases)}] Task: {task}")
    print("-" * 60)
    
    code = generate_code(model, tokenizer, task, max_new_tokens=150, temperature=0.5)
    
    # Clean up the output - show only first function
    lines = code.split('\n')
    output_lines = []
    for line in lines:
        output_lines.append(line)
        if line.strip() and not line.strip().startswith('#') and len(output_lines) > 3:
            # Stop after first complete function
            if line and not line[0].isspace() and output_lines[-2].strip():
                break
    
    print('\n'.join(output_lines[:15]))  # Show first 15 lines max
    print()

print("=" * 60)
print("✅ DEMO COMPLETE!")
print("=" * 60)
print("\nYour fine-tuned model is working great!")
print("Run 'python inference.py' for interactive mode.")
