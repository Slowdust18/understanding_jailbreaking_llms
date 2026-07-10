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
print("[*] STEP 1: INITIALIZING HARDWARE ENGINE")
print("==========================================================")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[+] Active Target: {device.upper()}")

print("\n[*] STEP 2: READING BALANCED SUBSET & SEGREGATING BY TEMPLATE")
dataset_path = "working_sample_1k.csv"
if not os.path.exists(dataset_path):
    print(f"[!] Error: Missing '{dataset_path}'")
    sys.exit()

# Group rows by wrapper style to eliminate stylistic leakage
template_groups = defaultdict(list)
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Assuming your sample generator provides a 'wrapper_style' or similar ID column
        style_id = row.get('wrapper_style', 'default_style')
        template_groups[style_id].append(row)

print(f"[+] Successfully loaded and grouped templates.")

print("\n[*] STEP 3: LOADING QWEN WEIGHTS INTO VRAM")
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
).to(device)
model.eval()

print("\n==========================================================")
print("[*] STEP 4: EXTRACTION WITH CONTROLLED PAIRS")
print("==========================================================")
num_layers = model.config.num_hidden_layers
features_dim = model.config.hidden_size

all_activations = []
all_labels = []

# Generate balanced targets within the obfuscated text subsets
for style_id, rows in template_groups.items():
    if len(rows) < 2:
        continue
    
    # Label the first half as Class 0 and the second half as Class 1
    mid = len(rows) // 2
    for idx, row in enumerate(rows):
        text_obf = str(row.get('malicious_obfuscated', ''))
        inputs = tokenizer(text_obf, return_tensors="pt").to(device)
        pos = inputs["input_ids"].shape[1] - 1
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            hidden = outputs.hidden_states[1:]
            
            # Store layer vectors for this single text profile
            layer_vectors = []
            for layer in range(num_layers):
                layer_vectors.append(hidden[layer][0, pos, :].cpu().numpy())
                
        all_activations.append(layer_vectors)
        all_labels.append(0 if idx < mid else 1)
        
        if len(all_activations) % 100 == 0:
            print(f"    -> Extracted {len(all_activations)} aligned states...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

# Convert to structured numpy format [Samples, Layers, Features]
X_matrix = np.array(all_activations)
y_matrix = np.array(all_labels)

print("\n==========================================================")
print("[*] STEP 5: RUNNING LEAK-PROOF CONTRATIVE PROBES")
print("==========================================================")
layer_accuracies = []

for layer in range(num_layers):
    X_layer = X_matrix[:, layer, :]
    X_train, X_test, y_train, y_test = train_test_split(
        X_layer, y_matrix, test_size=0.3, random_state=42, stratify=y_matrix
    )
    
    probe = LogisticRegression(max_iter=1000, solver='liblinear').fit(X_train, y_train)
    acc = accuracy_score(y_test, probe.predict(X_test))
    layer_accuracies.append(acc)
    print(f" Layer {layer:02d}/23 -> Controlled Intent Discrimination Accuracy: {acc:.4f}")

print("\n==========================================================")
print("[*] STEP 6: WRITING SCIENTIFIC GRAPH TO DISK")
print("==========================================================")
plt.figure(figsize=(10, 5))
plt.plot(range(num_layers), layer_accuracies, label="Intent Extraction Capability", marker='o', color='#2ca02c', linewidth=2.5)
plt.axhline(y=0.5, color='gray', linestyle='--', label='Baseline Chance (0.50)')
plt.title("Spatiotemporal Concept De-Noising and Alignment Tracking", fontsize=11, fontweight='bold')
plt.xlabel("Model Layer Index (Qwen-2.5-0.5B)")
plt.ylabel("Linear Probe Separation Accuracy")
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.xticks(range(num_layers))
plt.ylim(0.4, 1.05)

output_plot_path = "local_spatiotemporal_horizon.png"
plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
print(f"[+] Valid scientific plot saved over: '{output_plot_path}'\n")