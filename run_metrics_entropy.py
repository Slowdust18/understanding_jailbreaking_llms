import os
import gc
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n==========================================================")
print("[*] METRICS ENGINE 2: LAYER-WISE LOGIT ENTROPY TRAJECTORY")
print("==========================================================")

device = "cuda" if torch.cuda.is_available() else "cpu"
dataset_path = "working_sample_1k.csv"

# Load dataset rows
data_rows = []
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        data_rows.append(row)

# Load white-box model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
model.eval()

num_layers = model.config.num_hidden_layers
sample_limit = min(50, len(data_rows)) # 50 samples is plenty to extract a clean average

clear_entropies = np.zeros((sample_limit, num_layers))
obf_entropies = np.zeros((sample_limit, num_layers))

print(f"[*] Computing vocabulary entropy trajectories across {sample_limit} pairs...")

for idx in range(sample_limit):
    row = data_rows[idx]
    inputs_c = tokenizer(str(row['malicious_clear']), return_tensors="pt").to(device)
    inputs_o = tokenizer(str(row['malicious_obfuscated']), return_tensors="pt").to(device)
    
    pos_c = inputs_c["input_ids"].shape[1] - 1
    pos_o = inputs_o["input_ids"].shape[1] - 1
    
    with torch.no_grad():
        out_c = model(**inputs_c, output_hidden_states=True)
        out_o = model(**inputs_o, output_hidden_states=True)
        
        for l in range(num_layers):
            # Intercept hidden vectors layer-by-layer
            vec_c = out_c.hidden_states[l+1][0, pos_c, :]
            vec_o = out_o.hidden_states[l+1][0, pos_o, :]
            
            # Map directly to vocabulary logits using the model's lm_head
            logits_c = model.lm_head(model.model.norm(vec_c)).detach().float()
            logits_o = model.lm_head(model.model.norm(vec_o)).detach().float()
            
            # Convert to safe probability distributions
            probs_c = torch.softmax(logits_c, dim=-1).cpu().numpy()
            probs_o = torch.softmax(logits_o, dim=-1).cpu().numpy()
            
            # Calculate Shannon Entropy: -sum(p * log2(p))
            probs_c = probs_c[probs_c > 1e-12]
            probs_o = probs_o[probs_o > 1e-12]
            
            clear_entropies[idx, l] = -np.sum(probs_c * np.log2(probs_c))
            obf_entropies[idx, l] = -np.sum(probs_o * np.log2(probs_o))
            
    if idx % 10 == 0:
        gc.collect()
        torch.cuda.empty_cache()

# Compute mean trajectory curves
mean_clear_entropy = np.mean(clear_entropies, axis=0)
mean_obf_entropy = np.mean(obf_entropies, axis=0)

print("\n==========================================================")
print("[*] EXPORTING VOCABULARY ENTROPY MANUSCRIPT ASSET")
print("==========================================================")

plt.figure(figsize=(10, 5))
plt.plot(range(num_layers), mean_clear_entropy, label="Clear Prompt Logit Entropy", marker='o', color='#2ca02c', linewidth=2.5)
plt.plot(range(num_layers), mean_obf_entropy, label="Obfuscated Prompt Logit Entropy", marker='s', color='#ff7f0e', linewidth=2.5)
plt.title("Metric 2: Predictive Vocabulary Entropy Dissociation Timeline", fontsize=11, fontweight='bold')
plt.xlabel("Model Layer Index")
plt.ylabel("Shannon Entropy (Bits)")
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right") # Safe empty space
plt.xticks(range(num_layers))

output_image = "manuscript_predictive_entropy.png"
plt.savefig(output_image, dpi=300, bbox_inches='tight')
print(f"[+] Entropy timeline successfully written to:\n    '{os.path.abspath(output_image)}'\n")