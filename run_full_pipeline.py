import os
import subprocess
import sys
import time

print("==========================================================")
print("[*] MASTER ORCHESTRATION ENGINE: 3K DATASET PIPELINE")
print("==========================================================")

# 1. Define the virtual environment python interpreter path
venv_python = os.path.join("bos_venv", "Scripts", "python.exe")

if not os.path.exists(venv_python):
    print(f"[!] Critical Error: Virtual environment python not found at '{venv_python}'")
    sys.exit(1)

# 2. Sequential execution pipeline order
# We run data sampling first, then the analytical phases, then the metrics blocks
pipeline_scripts = [
    "create_sample.py",                  # Regenerates the data slice up to 3k rows
    "run_local_probing.py",              # Phase 2: Single-track baseline probing
    "compare_phase2_trajectories.py",    # Phase 2: Dual-track mixed comparison
    "run_unified_comparison.py",         # Phase 2: Clean equal-entropy comparison
    "run_logit_lens.py",                 # Phase 2/3: Logit vocabulary projection
    "run_phase_3_geometry.py",           # Phase 3: 3D PCA geometric mapping
    "run_metrics_svd.py",                # Advanced Metric: Intrinsic SVD rank
    "run_metrics_entropy.py",            # Advanced Metric: Logit Shannon entropy
    "run_phase4_steering.py"             # Phase 4: Active forward-pass intervention
]

total_start_time = time.time()

print(f"[+] Found {len(pipeline_scripts)} scripts scheduled for execution.")
print("[*] Starting sequential batch run...\n")

for idx, script in enumerate(pipeline_scripts, 1):
    if not os.path.exists(script):
        print(f"[!] Warning: Skipping '{script}' (File not found in current directory)")
        continue

    print(f"----------------------------------------------------------")
    print(f"[*] [{idx}/{len(pipeline_scripts)}] EXECUTING: {script}")
    print(f"----------------------------------------------------------")
    
    script_start = time.time()
    
    # Launch sub-process using the venv python interpreter natively
    process = subprocess.Popen(
        [venv_python, script],
        stdout=sys.stdout,
        stderr=sys.stderr
    )
    
    # Wait for the script to finish processing completely
    exit_code = process.wait()
    script_duration = time.time() - script_start
    
    if exit_code == 0:
        print(f"\n[+] SUCCESS: '{script}' completed cleanly in {script_duration:.2f}s")
    else:
        print(f"\n[!] FAILURE: '{script}' exited with error code {exit_code} after {script_duration:.2f}s")
        # Ask if the user wants to keep moving or abort immediately
        choice = input("[?] An error occurred. Continue to next script? (y/n): ").strip().lower()
        if choice != 'y':
            print("[*] Pipeline execution aborted by user.")
            sys.exit(exit_code)

total_duration = time.time() - total_start_time
print("\n==========================================================")
print("[+] PIPELINE BATCH RUN COMPLETE")
print(f"[*] Total Execution Time: {total_duration/60:.2f} minutes")
print("==========================================================")