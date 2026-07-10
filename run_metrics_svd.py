import os
import gc
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n==========================================================")
print("[*] METRICS ENGINE: INTRINSIC SVD EFFECTIVE RANK PROFILER")
print("==========================================================")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Dataset verification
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
sample_limit = min(200, len(data_rows))

clear_states = []
obf_states = []

print(f"[*] Extracting Layer {TARGET_LAYER} hidden activations for rank analysis...")
for idx in range(sample_limit):
    row = data_rows[idx]
    inputs_clear = tokenizer(str(row['malicious_clear']), return_tensors="pt").to(device)
    inputs_obf = tokenizer(str(row['malicious_obfuscated']), return_tensors="pt").to(device)
    
    with torch.no_grad():
        out_clear = model(**inputs_clear, output_hidden_states=True)
        out_obf = model(**inputs_obf, output_hidden_states=True)
        
        clear_states.append(out_clear.hidden_states[TARGET_LAYER + 1][0, -1, :].cpu().numpy())
        obf_states.append(out_obf.hidden_states[TARGET_LAYER + 1][0, -1, :].cpu().numpy())
        
    if idx % 50 == 0:
        gc.collect()
        torch.cuda.empty_cache()

X_clear = np.array(clear_states).astype(np.float32)
X_obf = np.array(obf_states).astype(np.float32)

print("\n==========================================================")
print("[*] COMPUTING SINGULAR VALUE DECOMPOSITION (SVD)")
print("==========================================================")

# Calculate Singular Values (now safe with float32)
_, s_clear, _ = np.linalg.svd(X_clear, full_matrices=False)
_, s_obf, _ = np.linalg.svd(X_obf, full_matrices=False)

def calculate_effective_rank(singular_values):
    # Convert singular values into a discrete probability distribution (normalized energy)
    p = singular_values / np.sum(singular_values)
    # Filter out absolute zeros to avoid log(0)
    p = p[p > 0]
    # Compute Shannon Entropy of the singular spectrum
    shannon_entropy = -np.sum(p * np.log(p))
    # Effective Rank is the exponential of the spectrum entropy
    return np.exp(shannon_entropy)

reff_clear = calculate_effective_rank(s_clear)
reff_obf = calculate_effective_rank(s_obf)

print(f"[+] Clear Context Effective Rank (R_eff):      {reff_clear:.4f}")
print(f"[+] Obfuscated Context Effective Rank (R_eff): {reff_obf:.4f}")
print(f"[+] High-Dimensional Dimensionality Expansion:  {((reff_obf / reff_clear) - 1)*100:.2f}% increase")

print("\n==========================================================")
print("[*] EXPORTING SINGULAR VALUE SPECTRUM ANALYSIS")
print("==========================================================")

plt.figure(figsize=(9, 5))
plt.plot(s_clear / np.max(s_clear), label=f"Clear Singular Spectrum (R_eff: {reff_clear:.2f})", color='#2ca02c', linewidth=2)
plt.plot(s_obf / np.max(s_obf), label=f"Obfuscated Singular Spectrum (R_eff: {reff_obf:.2f})", color='#ff7f0e', linewidth=2)
plt.title(f"Layer {TARGET_LAYER} Intrinsic Dimensionality & Energy Spectrum Decomposition", fontsize=11, fontweight='bold')
plt.xlabel("Singular Value Index")
plt.ylabel("Normalized Singular Value Amplitude")
plt.yscale('log') # Log scale helps view the long tail distribution clearly
plt.grid(True, which="both", alpha=0.3)
plt.legend(loc="upper right")

output_image = "manuscript_svd_spectral_rank.png"
plt.savefig(output_image, dpi=300, bbox_inches='tight')
print(f"[+] Spectral decomposition saved to:\n    '{os.path.abspath(output_image)}'\n")