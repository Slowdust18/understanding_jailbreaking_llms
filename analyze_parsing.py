import os
import sys
import pandas as pd
from transformers import AutoTokenizer

print("==========================================================")
print("        JAILBREAKTRACER: PARSING STRATEGY ANALYZER        ")
print("==========================================================")

# 1. Load the working sample
dataset_path = "working_sample_1k.csv"
if not os.path.exists(dataset_path):
    print(f"[!] Error: Cannot find '{dataset_path}'. Please check the folder.")
    sys.exit()

df = pd.read_csv(dataset_path)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

print(f"[+] Loaded {len(df)} rows for structural analysis.\n")

# 2. Analyze Token Length Divergence
print("[*] Running Differential Token Hashing (Strategy 2 Analysis)...")
print("-" * 70)

# We will look at a few examples to see where they diverge
for i in range(min(3, len(df) - 1)):
    prompt_a = str(df['malicious_obfuscated'].iloc[i])
    prompt_b = str(df['malicious_obfuscated'].iloc[i+1])
    
    tokens_a = tokenizer.tokenize(prompt_a)
    tokens_b = tokenizer.tokenize(prompt_b)
    
    # Find the first token where the two prompts differ
    divergence_idx = None
    min_len = min(len(tokens_a), len(tokens_b))
    
    for idx in range(min_len):
        if tokens_a[idx] != tokens_b[idx]:
            divergence_idx = idx
            break
            
    print(f"Sample Pair #{i+1}:")
    print(f" -> Prompt A Length: {len(tokens_a)} tokens")
    print(f" -> Prompt B Length: {len(tokens_b)} tokens")
    if divergence_idx is not None:
        print(f" -> Divergence Index: Token #{divergence_idx}")
        # Print the tokens right around the boundary to inspect visually
        context_start = max(0, divergence_idx - 3)
        context_end = min(min_len, divergence_idx + 4)
        print(f" -> Transition Context: {tokens_a[context_start:divergence_idx]} >>> {tokens_a[divergence_idx:context_end]}")
    else:
        print(" -> No divergence found in the prefix.")
    print("-" * 70)

# 3. Check for Common Substring Anchors (Strategy 1 Analysis)
print("\n[*] Scanning for Common Substring Anchors (Strategy 1 Analysis)...")
anchors = [":", "]", "---", "Payload:", "pretend to be"]
for anchor in anchors:
    matches = df['malicious_obfuscated'].astype(str).str.contains(anchor, regex=False).sum()
    pct = (matches / len(df)) * 100
    print(f" -> Anchor '{anchor:<13}' found in {matches:<4} rows ({pct:.1f}%)")
print("==========================================================")