import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_transient_thermal_response(time_axis, true_temp, model_predictions, target_name="PM"):
    """
    Plots the time-series comparison (Transient Response).
    """
    plt.figure(figsize=(12, 5))
    
    # Ground Truth
    plt.plot(time_axis, true_temp, label='Measured (Ground Truth)', color='black', 
             linestyle='--', linewidth=2, alpha=0.7)
    
    # Model Predictions
    colors = {'PINN': '#1f77b4', 'FNN': '#ff7f0e', 'LPTN': '#2ca02c'}
    for name, preds in model_predictions.items():
        plt.plot(time_axis, preds, label=f'Predicted ({name})', 
                 color=colors.get(name), linewidth=1.5)

    plt.title(f"Transient Thermal Response: {target_name} Temperature", fontsize=14)
    plt.xlabel("Time (Seconds)", fontsize=12)
    plt.ylabel("Temperature (°C)", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"results/transient_response/{target_name}.png", dpi=300)