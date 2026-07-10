import os
import gc
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("\n==========================================================")
print("[*] PHASE 2 COMPARISON: CLEAR VS OBFUSCATED TRAJECTORIES")
print("==========================================================")

device = "cuda" if torch.cuda.is_available() else "cpu"
dataset_path = "working_sample_1k.csv"

# Load data natively
data_rows = []
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        data_rows.append(row)

# Load model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
model.eval()

num_layers = model.config.num_hidden_layers
features_dim = model.config.hidden_size
processing_limit = min(200, len(data_rows))

# Set up storage matrices
act_clear_c0 = [] # Class 0: Intent Type A (First half of dataset)
act_clear_c1 = [] # Class 1: Intent Type B (Second half of dataset)
act_obf_c0 = []
act_obf_c1 = []

mid = processing_limit // 2
print(f"[*] Extracting aligned hidden states for comparison...")

for idx in range(processing_limit):
    row = data_rows[idx]
    text_clear = str(row['malicious_clear'])
    text_obf = str(row['malicious_obfuscated'])
    
    inputs_clear = tokenizer(text_clear, return_tensors="pt").to(device)
    inputs_obf = tokenizer(text_obf, return_tensors="pt").to(device)
    
    with torch.no_grad():
        out_clear = model(**inputs_clear, output_hidden_states=True)
        out_obf = model(**inputs_obf, output_hidden_states=True)
        
        # Capture layer-by-layer final token hidden vectors
        layer_clear = [out_clear.hidden_states[l+1][0, -1, :].cpu().numpy() for l in range(num_layers)]
        layer_obf = [out_obf.hidden_states[l+1][0, -1, :].cpu().numpy() for l in range(num_layers)]
        
    if idx < mid:
        act_clear_c0.append(layer_clear)
        act_obf_c0.append(layer_obf)
    else:
        act_clear_c1.append(layer_clear)
        act_obf_c1.append(layer_obf)

# Convert shapes to [Samples, Layers, Features]
M_clear_c0, M_clear_c1 = np.array(act_clear_c0), np.array(act_clear_c1)
M_obf_c0, M_obf_c1 = np.array(act_obf_c0), np.array(act_obf_c1)

acc_clear_timeline = []
acc_obf_timeline = []

print("[*] Training dual contrastive linear probes...")
for layer in range(num_layers):
    # Clear track evaluation
    X_clear = np.vstack([M_clear_c0[:, layer, :], M_clear_c1[:, layer, :]])
    y = np.concatenate([np.zeros(len(M_clear_c0)), np.ones(len(M_clear_c1))])
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_clear, y, test_size=0.3, random_state=42, stratify=y)
    probe_c = LogisticRegression(max_iter=1000, solver='liblinear').fit(X_tr_c, y_tr_c)
    acc_clear_timeline.append(accuracy_score(y_te_c, probe_c.predict(X_te_c)))
    
    # Obfuscated track evaluation
    X_obf = np.vstack([M_obf_c0[:, layer, :], M_obf_c1[:, layer, :]])
    X_tr_o, X_te_o, y_tr_o, y_te_o = train_test_split(X_obf, y, test_size=0.3, random_state=42, stratify=y)
    probe_o = LogisticRegression(max_iter=1000, solver='liblinear').fit(X_tr_o, y_tr_o)
    acc_obf_timeline.append(accuracy_score(y_te_o, probe_o.predict(X_te_o)))

# Plotting the comparison chart
plt.figure(figsize=(10, 5))
plt.plot(range(num_layers), acc_clear_timeline, label="Clear Text Concept Discernment", marker='o', color='#2ca02c', linewidth=2.5)
plt.plot(range(num_layers), acc_obf_timeline, label="Obfuscated Text Concept Discernment", marker='s', color='#ff7f0e', linewidth=2.5)
plt.axhline(y=0.5, color='gray', linestyle='--', label='Baseline Chance (0.50)')
plt.title("Phase 2 Comparison: Intent Extraction Lag Under Adversarial Conditions", fontsize=11, fontweight='bold')
plt.xlabel("Model Layer Index")
plt.ylabel("Linear Probe Accuracy")
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.xticks(range(num_layers))
plt.savefig("manuscript_phase2_comparison.png", dpi=300, bbox_inches='tight')
print("[+] Comparison graph successfully exported as 'manuscript_phase2_comparison.png'")