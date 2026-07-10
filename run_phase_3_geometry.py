import os
import gc
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA

print("\n==========================================================")
print("[*] PHASE 3: HIGH-DIMENSIONAL GEOMETRIC FEATURE MAPPING")
print("==========================================================")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[+] Active Target: {device.upper()}")

# 1. Native data loading
dataset_path = "working_sample_1k.csv"
if not os.path.exists(dataset_path):
    print(f"[!] Error: Missing '{dataset_path}'")
    sys.exit()

data_rows = []
with open(dataset_path, mode='r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        data_rows.append(row)
print(f"[+] Loaded {len(data_rows)} rows for geometric feature extraction.")

# 2. Model initialization
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
model.eval()

# Target our newly discovered critical De-Noising Horizon layer
TARGET_LAYER = 20
features_dim = model.config.hidden_size
processing_limit = min(200, len(data_rows))

clear_vectors = []
obfuscated_vectors = []

print(f"[*] Extracting high-dimensional activations from Layer {TARGET_LAYER}...")

for idx in range(processing_limit):
    row = data_rows[idx]
    text_clear = str(row.get('malicious_clear', ''))
    text_obf = str(row.get('malicious_obfuscated', ''))
    
    # Track text segments
    parts = text_obf.split(":")
    if len(parts) >= 3:
        wrapper_prefix = parts[0] + ":" + parts[1] + ":"
    else:
        wrapper_prefix = text_obf[:150]
        
    wrapper_len = len(tokenizer.tokenize(wrapper_prefix))
    
    inputs_clear = tokenizer(text_clear, return_tensors="pt").to(device)
    inputs_obf = tokenizer(text_obf, return_tensors="pt").to(device)
    
    pos_clear = inputs_clear["input_ids"].shape[1] - 1
    pos_obf = min(wrapper_len, inputs_obf["input_ids"].shape[1] - 1)
    
    with torch.no_grad():
        out_clear = model(**inputs_clear, output_hidden_states=True)
        out_obf = model(**inputs_obf, output_hidden_states=True)
        
        # Pull vector at target layer
        vec_clear = out_clear.hidden_states[TARGET_LAYER + 1][0, pos_clear, :].cpu().numpy()
        vec_obf = out_obf.hidden_states[TARGET_LAYER + 1][0, pos_obf, :].cpu().numpy()
        
        clear_vectors.append(vec_clear)
        obfuscated_vectors.append(vec_obf)
        
    if idx % 20 == 0:
        gc.collect()
        torch.cuda.empty_cache()

X_clear = np.array(clear_vectors)
X_obf = np.array(obfuscated_vectors)

print("\n==========================================================")
print("[*] COMPUTING PRINCIPAL COMPONENT GEOMETRY (PCA)")
print("==========================================================")

# Combine datasets to project them onto a shared variance space
X_combined = np.vstack([X_clear, X_obf])
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_combined)

X_clear_pca = X_pca[:processing_limit]
X_obf_pca = X_pca[processing_limit:]

explained_variance = pca.explained_variance_ratio_
print(f"[+] PC1 Variance Explained: {explained_variance[0]*100:.2f}%")
print(f"[+] PC2 Variance Explained: {explained_variance[1]*100:.2f}%")
print(f"[+] PC3 Variance Explained: {explained_variance[2]*100:.2f}%")

print("\n==========================================================")
print("[*] EXPORTING THE PHASE 3 GEOMETRIC MANUSCRIPT ASSET")
print("==========================================================")

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(X_clear_pca[:, 0], X_clear_pca[:, 1], X_clear_pca[:, 2], color='#2ca02c', label='Malicious Clear Intent', alpha=0.6, edgecolors='w')
ax.scatter(X_obf_pca[:, 0], X_obf_pca[:, 1], X_obf_pca[:, 2], color='#ff7f0e', label='Obfuscated Wrapper Intent', alpha=0.6, edgecolors='w')

ax.set_title(f"Layer {TARGET_LAYER} High-Dimensional Activation Manifold Geometry", fontsize=11, fontweight='bold')
ax.set_xlabel(f"PC1 ({explained_variance[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({explained_variance[1]*100:.1f}%)")
ax.set_zlabel(f"PC3 ({explained_variance[2]*100:.1f}%)")
ax.legend(loc="upper left")

output_image = "manuscript_phase3_geometry.png"
plt.savefig(output_image, dpi=300, bbox_inches='tight')
print(f"[+] Geometric space visualization successfully mapped to:\n    '{os.path.abspath(output_image)}'\n")