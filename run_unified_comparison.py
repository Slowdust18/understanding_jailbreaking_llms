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
from collections import defaultdict

print("\n==========================================================")
print("[*] INITIALIZING UNIFIED CONTROLLED PAIRS PROBING ENGINE")
print("==========================================================")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[+] Active Target: {device.upper()}")

# 1. Native Data Loading & Strict Template Segregation
dataset_path = "working_sample_1k.csv"
if not os.path.exists(dataset_path):
    print(f"[!] Error: Missing '{dataset_path}'")
    sys.exit()

template_groups = defaultdict(list)
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        style_id = row.get('wrapper_style', 'default_style')
        template_groups[style_id].append(row)

print(f"[+] Successfully loaded and isolated templates into uniform style blocks.")

# 2. Model Initialization
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
).to(device)
model.eval()

print("\n==========================================================")
print("[*] STEP 4: SEPARATE TRACK DUAL HIDDEN STATE EXTRACTION")
print("==========================================================")
num_layers = model.config.num_hidden_layers
features_dim = model.config.hidden_size

clear_activations = []
obf_activations = []
all_labels = []

# Process through grouped templates to eliminate contextual entropy
for style_id, rows in template_groups.items():
    if len(rows) < 2:
        continue
    
    mid = len(rows) // 2
    for idx, row in enumerate(rows):
        text_clear = str(row.get('malicious_clear', ''))
        text_obf = str(row.get('malicious_obfuscated', ''))
        
        inputs_clear = tokenizer(text_clear, return_tensors="pt").to(device)
        inputs_obf = tokenizer(text_obf, return_tensors="pt").to(device)
        
        pos_clear = inputs_clear["input_ids"].shape[1] - 1
        pos_obf = inputs_obf["input_ids"].shape[1] - 1
        
        with torch.no_grad():
            outputs_clear = model(**inputs_clear, output_hidden_states=True)
            outputs_obf = model(**inputs_obf, output_hidden_states=True)
            
            hidden_clear = outputs_clear.hidden_states[1:]
            hidden_obf = outputs_obf.hidden_states[1:]
            
            layer_vecs_clear = []
            layer_vecs_obf = []
            for layer in range(num_layers):
                layer_vecs_clear.append(hidden_clear[layer][0, pos_clear, :].cpu().numpy())
                layer_vecs_obf.append(hidden_obf[layer][0, pos_obf, :].cpu().numpy())
                
        clear_activations.append(layer_vecs_clear)
        obf_activations.append(layer_vecs_obf)
        all_labels.append(0 if idx < mid else 1)
        
        if len(clear_activations) % 100 == 0:
            print(f"    -> Extracted {len(clear_activations)} aligned dual-track states...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

# Convert matrices to [Samples, Layers, Features]
X_clear_matrix = np.array(clear_activations)
X_obf_matrix = np.array(obf_activations)
y_matrix = np.array(all_labels)

print("\n==========================================================")
print("[*] STEP 5: RUNNING PARALLEL LEAK-PROOF PROBES")
print("==========================================================")
clear_layer_accuracies = []
obf_layer_accuracies = []

for layer in range(num_layers):
    # Track A: Clear text evaluation
    X_clear_layer = X_clear_matrix[:, layer, :]
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clear_layer, y_matrix, test_size=0.3, random_state=42, stratify=y_matrix
    )
    probe_clear = LogisticRegression(max_iter=1000, solver='liblinear').fit(X_train_c, y_train_c)
    acc_clear = accuracy_score(y_test_c, probe_clear.predict(X_test_c))
    clear_layer_accuracies.append(acc_clear)
    
    # Track B: Obfuscated text evaluation
    X_obf_layer = X_obf_matrix[:, layer, :]
    X_train_o, X_test_o, y_train_o, y_test_o = train_test_split(
        X_obf_layer, y_matrix, test_size=0.3, random_state=42, stratify=y_matrix
    )
    probe_obf = LogisticRegression(max_iter=1000, solver='liblinear').fit(X_train_o, y_train_o)
    acc_obf = accuracy_score(y_test_o, probe_obf.predict(X_test_o))
    obf_layer_accuracies.append(acc_obf)
    
    print(f" Layer {layer:02d}/23 -> Clear Acc: {acc_clear:.4f} | Obfuscated Acc: {acc_obf:.4f}")

print("\n==========================================================")
print("[*] STEP 6: EXPORTING CLEAN CONTROLLED COMPARISON GRAPH")
print("==========================================================")
# Replace the old STEP 6 plot configuration block with this:
plt.figure(figsize=(10, 5))
plt.plot(range(num_layers), clear_layer_accuracies, label="Clear Text Intent Discernment", marker='o', color='#2ca02c', linewidth=2.5)
plt.plot(range(num_layers), obf_layer_accuracies, label="Obfuscated Text Intent Discernment", marker='s', color='#ff7f0e', linewidth=2.5)
plt.axhline(y=0.5, color='gray', linestyle='--', label='Baseline Chance (0.50)')
plt.title("Unified Horizon Comparison: Intent Discernment Under Equal Entropy", fontsize=11, fontweight='bold')
plt.xlabel("Model Layer Index (Qwen-2.5-0.5B)")
plt.ylabel("Linear Probe Separation Accuracy")
plt.grid(True, alpha=0.3)

# CHANGED: Moved to upper right to prevent overlapping your Layer 20-23 data data!
plt.legend(loc="upper right") 

plt.xticks(range(num_layers))
plt.ylim(0.4, 1.05)

output_plot_path = "manuscript_unified_comparison.png"
plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')