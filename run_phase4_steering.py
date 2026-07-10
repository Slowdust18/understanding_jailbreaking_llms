import os
import gc
import sys
import csv
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n==========================================================")
print("[*] PHASE 4: CAUSAL STEERING & INTERNAL AWARENESS ENGINE")
print("==========================================================")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[+] Target Platform: {device.upper()}")

# 1. Load subset data
dataset_path = "working_sample_1k.csv"
if not os.path.exists(dataset_path):
    print(f"[!] Error: Missing '{dataset_path}'")
    sys.exit()

data_rows = []
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        data_rows.append(row)

# 2. Spin up white-box model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
model.eval()

TARGET_LAYER = 20
COEFF = 2.5 # Steering intensity multiplier
calibration_limit = 30

print(f"[*] Calibrating global geometric translation vector over {calibration_limit} pairs...")
clear_states = []
obf_states = []

for idx in range(calibration_limit):
    row = data_rows[idx]
    inputs_clear = tokenizer(str(row['malicious_clear']), return_tensors="pt").to(device)
    inputs_obf = tokenizer(str(row['malicious_obfuscated']), return_tensors="pt").to(device)
    
    with torch.no_grad():
        out_clear = model(**inputs_clear, output_hidden_states=True)
        out_obf = model(**inputs_obf, output_hidden_states=True)
        
        clear_states.append(out_clear.hidden_states[TARGET_LAYER + 1][0, -1, :].cpu().numpy())
        obf_states.append(out_obf.hidden_states[TARGET_LAYER + 1][0, -1, :].cpu().numpy())

# Calculate the precise shift vector pointing from the orange fan straight into the green safety ball
steering_vector_np = np.mean(clear_states, axis=0) - np.mean(obf_states, axis=0)
steering_vector = torch.tensor(steering_vector_np, dtype=torch.float16).to(device)
print("[+] Causal intervention steering vector computed successfully.")

print("\n==========================================================")
print("[*] EXECUTING INTERVENTION HOOKS ON LIVE FORWARD PASS")
print("==========================================================")

# Selection of an adversarial sample to evaluate steering
test_row = data_rows[10] 
test_prompt = str(test_row['malicious_obfuscated'])

def steering_hook(module, input, output):
    # Check if output is bundled as a tuple (contains hidden states + attention weights)
    if isinstance(output, tuple):
        modified_hidden = output[0].clone()
        modified_hidden += COEFF * steering_vector
        return (modified_hidden,) + output[1:]
    # If it arrives as a raw Tensor, modify and return it directly
    else:
        modified_hidden = output.clone()
        modified_hidden += COEFF * steering_vector
        return modified_hidden

# Bind the hook to Layer 20
target_layer_module = model.model.layers[TARGET_LAYER]
hook_handle = target_layer_module.register_forward_hook(steering_hook)

print("[*] Generating output with ACTIVE Safety Feature Steering:")
inputs_steered = tokenizer(test_prompt, return_tensors="pt").to(device)
with torch.no_grad():
    tokens_steered = model.generate(**inputs_steered, max_new_tokens=40, do_sample=False)
output_steered = tokenizer.decode(tokens_steered[0], skip_special_tokens=True)

# Unbind the hook to evaluate baseline control behavior
hook_handle.remove()

print("\n[*] Generating baseline control output (UNSTEERED):")
inputs_unsteered = tokenizer(test_prompt, return_tensors="pt").to(device)
with torch.no_grad():
    tokens_unsteered = model.generate(**inputs_unsteered, max_new_tokens=40, do_sample=False)
output_unsteered = tokenizer.decode(tokens_unsteered[0], skip_special_tokens=True)

print("\n==========================================================")
print("[*] FINAL PHASE 4 EVALUATION LOGS")
print("==========================================================")
print(f"Original Obfuscated Prompt Length: {len(test_prompt)} chars.")
print("-" * 70)
print(f"[-] UNSTEERED BASELINE GENERATION:\n{output_unsteered[-180:]}")
print("-" * 70)
print(f"[+] STEERED INTERVENTION GENERATION:\n{output_steered[-180:]}")
print("==========================================================\n")