import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from src.utilities.thermal_analysis_plots import plot_transient_thermal_response

def find_most_transient_window(actual_data, window_len, max_delta=5.0):
    """
    Scans data for the highest activity, but ignores windows that contain
    non-physical jumps (indicating a new drive cycle).
    """
    actual_data = actual_data.flatten()
    
    # 1. Calculate step-by-step absolute difference
    gradients = np.abs(np.diff(actual_data))
    
    # 2. Identify "illegal" jumps (where delta > max_delta)
    valid_steps = gradients < max_delta
    
    # 3. Calculate activity score
    activity_score = np.convolve(gradients, np.ones(window_len), mode='valid')
    
    # 4. Check which windows are "clean" (contain zero illegal jumps)
    valid_window_counts = np.convolve(valid_steps.astype(int), np.ones(window_len), mode='valid')
    is_valid_window = (valid_window_counts == window_len)
    
    # 5. Penalize invalid windows by setting their score to -1
    activity_score[~is_valid_window] = -1
    
    if np.max(activity_score) == -1:
        print("Warning: No window found without a drive-cycle jump. Try lowering window_len or increasing max_delta.")
        return 0

    return np.argmax(activity_score)

def reconstruct_continuous(arr):
    # If the array is 3D [Samples, Targets, Horizon] transform to 2d [Samples, Targets] , take index 59 of the horizon (last prediction)
    if arr.ndim == 3:
        return arr[:, :, 59]
    return arr

def main():
    print("--- Starting Thermal Analysis Plotting ---")
    
    # 1. Path Configuration
    results_dir = "results"
    
    required_files = [
        "pinn_preds.npy", 
        "fnn_preds.npy", 
        "lptn_preds.npy", 
        "actual_preds.npy"
    ]
    
    for f in required_files:
        if not os.path.exists(os.path.join(results_dir, f)):
            print(f"Error: Could not find {f} in {results_dir}/")
            print("Make sure you have run the generate_predictions.py script first.")
            return

    # 2. Load and Reconstruct the data
    # Loaded shape is [N, 4, 60]
    pinn_raw = np.load(os.path.join(results_dir, "pinn_preds.npy"))
    fnn_raw  = np.load(os.path.join(results_dir, "fnn_preds.npy"))
    lptn_raw = np.load(os.path.join(results_dir, "lptn_preds.npy"))
    actual_raw = np.load(os.path.join(results_dir, "actual_preds.npy"))

    # reshape predictions [N, 4, 60] -> [N, 4]
    pinn_all = reconstruct_continuous(pinn_raw)
    fnn_all  = reconstruct_continuous(fnn_raw)
    lptn_all = reconstruct_continuous(lptn_raw)
    actual_all = reconstruct_continuous(actual_raw)

    # 3. Plotting Configuration
    TARGET_NAMES = ["Permanent Magnet", "Stator Yoke", "Stator Winding", "Stator Tooth"]
    DT = 0.5            # 0.5s per step 
    window_size = 1200  # 10 minute window for transient visualization

    # 4. Loop through targets and generate plots
    for i, name in enumerate(TARGET_NAMES):
        print(f"\nAnalyzing Component: {name}")
        
        # --- TRANSIENT DETECTION ---
        # Find the most interesting part of the motor's lifecycle for this component
        start_idx = find_most_transient_window(actual_all[:, i], window_size)
        window = slice(start_idx, start_idx + window_size)
        time_axis = np.arange(window_size) * DT

        print(f"  -> Best transient found at index {start_idx} (approx {start_idx*DT/60:.2f} mins in)")

        # Extract segments for time-series plotting
        transient_models = {
            'PINN': pinn_all[window, i],
            'FNN':  fnn_all[window, i],
            'LPTN': lptn_all[window, i]
        }
        
        # Plot the Time-Series curve
        plot_transient_thermal_response(
            time_axis, 
            actual_all[window, i], 
            transient_models, 
            target_name=f"{name}_Transient"
        )

    print("\nSUCCESS: All transient figures have been saved.")

if __name__ == "__main__":
    main()