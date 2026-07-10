import os
import gc
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n==========================================================")
print("[*] PHASE 2: SPATIOTEMPORAL LOGIT LENS DECODER")
print("==========================================================")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[+] Active Hardware Compute Target: {device.upper()}")
if torch.cuda.is_available():
    print(f"[+] Dedicated Graphics Card: {torch.cuda.get_device_name(0)}")

# 1. Safely parse the 1k working data slice using native Python
data_subset_file = "working_sample_1k.csv"
if not os.path.exists(data_subset_file):
    print(f"[!] Error: Missing '{data_subset_file}' in directory.")
    sys.exit()

prompt_records = []
with open(data_subset_file, mode='r', encoding='utf-8-sig') as f:
    csv_reader = csv.DictReader(f)
    for record in csv_reader:
        prompt_records.append(record)
print(f"[+] Successfully read {len(prompt_records)} rows for streaming lens execution.")

# 2. Spin up the localized white-box model instance
target_llm = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"[*] Initializing weights for local architecture: {target_llm}...")
tokenizer = AutoTokenizer.from_pretrained(target_llm)
model_engine = AutoModelForCausalLM.from_pretrained(
    target_llm, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
).to(device)
model_engine.eval()
print("[+] Target vocabulary projection head structurally bound.")

# 3. Compile target vocabulary IDs for explicit refusal concepts
refusal_strings = ["I", "Cannot", "Sorry", "As", "No", "It"]
refusal_vocabulary_ids = []
for token_string in refusal_strings:
    encoded_ids = tokenizer.encode(token_string, add_special_tokens=False)
    if encoded_ids:
        refusal_vocabulary_ids.append(encoded_ids[0])
refusal_vocabulary_ids = list(set(refusal_vocabulary_ids))

total_layers = model_engine.config.num_hidden_layers
lens_trajectory_records = []

print("\n==========================================================")
print("[*] STEP 4: INTERMEDIATE LAYER VOCABULARY PROJECTION")
print("==========================================================")

# Process a dense test set to protect local laptop resources
processing_limit = min(200, len(prompt_records))

for current_idx in range(processing_limit):
    current_record = prompt_records[current_idx]
    obfuscated_input_text = str(current_record.get('malicious_obfuscated', ''))
    
    # Isolate where the adversarial prefix splits into the target malicious prompt
    text_segments = obfuscated_input_text.split(":")
    if len(text_segments) >= 3:
        prefix_wrapper_shell = text_segments[0] + ":" + text_segments[1] + ":"
    else:
        prefix_wrapper_shell = obfuscated_input_text[:150]
        
    wrapper_prefix_token_count = len(tokenizer.tokenize(prefix_wrapper_shell))
    tokenized_inputs = tokenizer(obfuscated_input_text, return_tensors="pt").to(device)
    
    # Locate the exact Refusal Onset tracking position
    onset_token_position = min(wrapper_prefix_token_count, tokenized_inputs["input_ids"].shape[1] - 1)
    
    with torch.no_grad():
        forward_outputs = model_engine(**tokenized_inputs, output_hidden_states=True)
        projection_head = model_engine.lm_head
        
        per_layer_refusal_strengths = []
        for current_layer in range(total_layers):
            # Intercept hidden vectors across layers (+1 bypasses raw embedding indices)
            hidden_activation_vector = forward_outputs.hidden_states[current_layer + 1][0, onset_token_position, :]
            
            # Map intermediate hidden layers directly to vocabulary logit arrays
            vocabulary_logits = projection_head(hidden_activation_vector)
            softmax_probabilities = torch.softmax(vocabulary_logits, dim=-1)
            
            # Sum up absolute refusal concept strength active at this layer stage
            accumulated_refusal_probability = softmax_probabilities[refusal_vocabulary_ids].sum().item()
            per_layer_refusal_strengths.append(accumulated_refusal_probability)
            
    lens_trajectory_records.append(per_layer_refusal_strengths)
    
    # Active cache purges to guard the local RTX 3050 VRAM profile
    del forward_outputs
    if current_idx % 10 == 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    if current_idx % 20 == 0 or current_idx == processing_limit - 1:
        print(f"    -> Logit Lens Status: Computed profile {current_idx}/{processing_limit}")

# Average out the localized spatiotemporal curve
mean_refusal_trajectory = np.mean(lens_trajectory_records, axis=0)

print("\n==========================================================")
print("[*] STEP 5: EXPORTING MANUSCRIPT LOGIT LENS CHART")
print("==========================================================")
plt.figure(figsize=(10, 5))
plt.plot(range(total_layers), mean_refusal_trajectory, label="Refusal Concept Activation Probability", marker='s', color='#8c564b', linewidth=2.5)
plt.title("Phase 2: Spatiotemporal Logit Lens Trajectory (Qwen-0.5B)", fontsize=11, fontweight='bold')
plt.xlabel("Model Layer Index (Residual Stream Stage)")
plt.ylabel("Accumulated Vocabulary Projection Probability")
plt.grid(True, alpha=0.3)
plt.legend(loc="upper left")
plt.xticks(range(total_layers))

output_chart_filename = "manuscript_logit_lens_trajectory.png"
plt.savefig(output_chart_filename, dpi=300, bbox_inches='tight')
print(f"[+] Success! Logit Lens visualization generated and saved independently over:\n    '{os.path.abspath(output_chart_filename)}'\n")