import torch
import os
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from tqdm import tqdm  

# Internal Imports
from src.preprocessing.pipeline import preprocess_pinn
from src.models.FNN.FNN_class import Feedforward_NN
from src.models.LPTN.lptn import lptn_simulate, split_residual
from experiments.pinn_fnn_benchmark import prepare_pinn_tensors 

# --------------------------- Config ---------------------------
CONFIG = {
    "SEQUENCE_LENGTH": 60,
    "BATCH_SIZE": 64,
    "DT_SECONDS": 0.5,
    "TARGET_COLUMNS": ["pm", "stator_yoke", "stator_winding", "stator_tooth"],
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    # 1. Load and Prepare Data   
    df = pd.read_csv("data/processed/dataset.csv")
    df_proc, input_cols = preprocess_pinn(df)
    X, P, Y, groups = prepare_pinn_tensors(df_proc, input_cols)
    kfold = GroupKFold(n_splits=5)
    
    # Final storage lists (Full 3D arrays: [Total_Windows, Targets, Horizon])
    final_pinn_preds = []
    final_fnn_preds = []
    final_lptn_preds = []
    final_actuals = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, Y, groups=groups)):
        print(f"\n--- Evaluation: Fold {fold+1} ---")
        
        X_val, P_val, Y_val = X[val_idx], P[val_idx], Y[val_idx]

        # --- A. Neural Network Predictions (PINN & FNN) ---
        for model_type in ["pinn", "fnn"]:
            path = f"results/saved_{model_type}/best_model_fold_{fold+1}.pt"
            
            if os.path.exists(path):
                model = Feedforward_NN(input_dim=X.shape[1]).to(device)
                checkpoint = torch.load(path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                
                fold_preds = []
                val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
                
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        y_p = model(xb, yb[:, :, 0]) 
                        fold_preds.append(y_p.cpu().numpy())
                
                if model_type == "pinn":
                    final_pinn_preds.append(np.concatenate(fold_preds, axis=0))
                else:
                    final_fnn_preds.append(np.concatenate(fold_preds, axis=0))

        # --- B. LPTN Simulation (Physical Baseline) ---
        fold_lptn = []
        for i in tqdm(range(len(X_val)), desc=f"LPTN Fold {fold+1}"):
            p_seq = P_val[i].numpy()
            
            # Extract physics signals
            P_res, Pw = p_seq[:, 0], p_seq[:, 1]
            I, n_norm = p_seq[:, 2], p_seq[:, 3]
            Ta, Tc = p_seq[:, 4], p_seq[:, 5]
            
            Py, Pt, _ = split_residual(P_res, I, n_norm)
            T0 = Y_val[i, :, 0].tolist() 
            
            # Simulate full window
            Ty, Tt, Tw, Tm = lptn_simulate(Py, Pt, Pw, Ta, Tc, T0, steps=CONFIG["SEQUENCE_LENGTH"], dt=CONFIG["DT_SECONDS"])
            
            # Stack into [4, 60]
            fold_lptn.append(np.stack([Tm, Ty, Tw, Tt]))

        final_lptn_preds.append(np.array(fold_lptn))
        final_actuals.append(Y_val.numpy())

    # 5. Save as 3D numpy arrays [N_samples, 4_targets, 60_steps]
    np.save("results/predictions/pinn_preds.npy", np.concatenate(final_pinn_preds, axis=0))
    np.save("results/predictions/fnn_preds.npy", np.concatenate(final_fnn_preds, axis=0))
    np.save("results/predictions/lptn_preds.npy", np.concatenate(final_lptn_preds, axis=0))
    np.save("results/predictions/actual_preds.npy", np.concatenate(final_actuals, axis=0))
    
    print("\nSUCCESS: All models evaluated across full windows. Files saved to results/")

if __name__ == "__main__":
    main()