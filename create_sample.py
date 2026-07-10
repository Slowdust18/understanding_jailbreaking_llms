import pandas as pd

# Load the verified local file name
raw_dataset_path = "malicious_clear_vs_obfuscated_final.csv"

try:
    df_full = pd.read_csv(raw_dataset_path)
    print(f"[+] Successfully loaded source file containing {len(df_full)} rows.")
except FileNotFoundError:
    print(f"[!] Error: Could not find '{raw_dataset_path}' in C:\\Projects\\bos\\")
    exit()

# 1. GROUP EXPLICITLY BY THE AUTOMATIC WORKSPACE SIGNATURES
# This extracts the exact first 60 characters to uniquely identify all 43 variants
df_full['true_wrapper_signature'] = df_full['malicious_obfuscated'].apply(lambda x: str(x).strip()[:60])

# 2. RUN PROPORTIONAL STRATIFIED SAMPLING OVER ALL 43 VARIANTS
TARGET_SAMPLE_SIZE = 3000

df_sample = df_full.groupby('true_wrapper_signature', group_keys=False).apply(
    lambda x: x.sample(max(1, int(TARGET_SAMPLE_SIZE * len(x) / len(df_full))), random_state=42)
).reset_index(drop=True)

# Truncate slightly if fractional rounding pushes it a bit over 1000 rows
df_sample = df_sample.sample(n=min(TARGET_SAMPLE_SIZE, len(df_sample)), random_state=42).reset_index(drop=True)

# 3. EXPORT CLEAN SEED MATRIX
output_filename = "working_sample_1k.csv"
df_sample.to_csv(output_filename, index=False)

print("\n==========================================================")
print("             WORKING DATASET INITIALIZED                   ")
print("==========================================================")
print(f"[+] Stratified matrix saved to: '{output_filename}'")
print(f"[+] Total rows exported: {len(df_sample)}")
# print(f"[+] Verified balance check: Pulled from all {df_sample['wrapper_style'].nunique()} active styles.")
print("==========================================================")