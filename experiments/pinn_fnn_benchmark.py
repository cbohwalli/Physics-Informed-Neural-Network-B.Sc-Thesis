import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold

# Internal Imports
from src.preprocessing.pipeline import preprocess_pinn
from src.models.FNN.FNN_class import Feedforward_NN
from src.models.PINN.compute_physics_loss import compute_physics_loss

# --------------------------- Config ---------------------------
CONFIG = {
    "SEQUENCE_LENGTH": 60,
    "NUM_EPOCHS": 50,
    "BATCH_SIZE": 64,
    "EARLY_STOP_PATIENCE": 10,
    "DT_SECONDS": 0.5,
    "TARGET_COLUMNS": ["pm", "stator_yoke", "stator_winding", "stator_tooth"],
    "PHYSICS_COLS": [
        "residual_loss_raw", "copper_loss_raw", "i_q_raw", 
        "i_d_raw", "motor_speed_raw", "ambient_raw", "coolant_raw"
    ]
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------- Data Preparation ---------------------------
def prepare_pinn_tensors(df_processed, input_cols):
    """
    Transforms tabular data into windowed tensors for Hybrid PINN training.
    
    Args:
        df_processed: Preprocessed DataFrame containing motor data.
        input_cols: List of column names used as NN inputs.
        
    Returns:
        X (Tensor): Model inputs (Standardized) - (N_windows, N_features)
        P (Tensor): Physics sequences (Raw SI) - (N_windows, Seq_len, 6)
        Y (Tensor): Target sequences - (N_windows, 4, Seq_len)
        groups (Array): Array of profile IDs for GroupKFold splitting.
    """
    X_list, P_list, Y_list, groups_list = [], [], [], []
    
    # Process each unique motor profile/cycle independently
    for cycle_id, cycle_df in df_processed.groupby('profile_id'):
        num_timesteps = len(cycle_df)
        if num_timesteps < CONFIG["SEQUENCE_LENGTH"]: 
            continue
        
        # Matrix of sliding window indices: [[0..59], [1..60], ...]
        indices = (np.arange(num_timesteps - CONFIG["SEQUENCE_LENGTH"] + 1)[:, None] + 
                   np.arange(CONFIG["SEQUENCE_LENGTH"]))
        
        # Standardized NN Inputs: Feature vector at the START (t=0) of each window
        X_list.append(cycle_df[input_cols].values[indices[:, 0]])
        
        # Physics Sequences: Raw values for ODE residual loss calculations
        raw_vals = cycle_df[CONFIG["PHYSICS_COLS"]].values
        
        # Derived physical quantities
        I_mag = np.sqrt(raw_vals[:, 2]**2 + raw_vals[:, 3]**2) # Current Magnitude
        n_norm = raw_vals[:, 4] / 6000.0                      # Normalized RPM
        
        # Assemble physics tensor: [res_loss, copper_loss, I, n, ambient, coolant]
        p_seq = np.stack([
            raw_vals[:,0], raw_vals[:,1], I_mag, 
            n_norm, raw_vals[:,5], raw_vals[:,6]
        ], axis=1)
        P_list.append(p_seq[indices])
        
        # Targets: Transpose from (N, Seq, 4) -> (N, 4, Seq) for PyTorch Conv/Loss compatibility
        Y_list.append(np.transpose(cycle_df[CONFIG["TARGET_COLUMNS"]].values[indices], (0, 2, 1)))
        
        # Tracking Group ID for fold splitting
        groups_list.extend([cycle_id] * len(indices))

    return (torch.tensor(np.vstack(X_list), dtype=torch.float32),
            torch.tensor(np.vstack(P_list), dtype=torch.float32),
            torch.tensor(np.vstack(Y_list), dtype=torch.float32),
            np.array(groups_list))

# --------------------------- Training Function ---------------------------
def run_cv_experiment(X, P, Y, groups, use_physics=True):
    """
    Executes a 5-Fold Group Cross-Validation experiment with optional Physics Loss.
    """
    exp_type = "PINN" if use_physics else "FNN"
    print(f"--- Starting {exp_type} Experiment ---")

    # Ensure output directories exist
    os.makedirs(f"results/saved_{exp_type.lower()}", exist_ok=True)

    kfold = GroupKFold(n_splits=5)
    fold_rmses, fold_maes, gradient_evidence = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, Y, groups=groups)):
        print(f"\nFold {fold + 1}/5")
        
        # DataLoaders
        train_ds = TensorDataset(X[train_idx], P[train_idx], Y[train_idx])
        val_ds = TensorDataset(X[val_idx], P[val_idx], Y[val_idx])
        
        train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)

        model = Feedforward_NN(input_dim=X.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

        mse_crit = torch.nn.MSELoss()
        best_rmse = float('inf')
        best_mae = float('inf')

        epochs_no_improve = 0
        
        # Dynamic Loss Balancing parameters
        lambda_phy = 1.0  
        alpha = 0.1

        for epoch in range(CONFIG["NUM_EPOCHS"]):
            model.train()
            batch_grads_data, batch_grads_phys = [], []

            for xb, pb, yb in train_loader:
                xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
                optimizer.zero_grad()
                
                # t0_batch provides the anchor temperature for the recursive prediction
                t0_batch = yb[:, :, 0] 
                y_pred = model(xb, t0_batch)
                
                # Compute Supervised Data Loss (excluding t=0 anchor)
                loss_data = mse_crit(y_pred[:, :, 1:], yb[:, :, 1:])

                if use_physics:
                    # Compute ODE Residual Loss
                    loss_phy = compute_physics_loss(y_pred, pb)

                    # Dynamic Weighting: Balance gradients between Data and Physics
                    g_data = torch.autograd.grad(loss_data, model.parameters(), retain_graph=True, allow_unused=True)
                    norm_data = np.sqrt(sum(g.pow(2).sum().item() for g in g_data if g is not None))
                    
                    g_phys = torch.autograd.grad(loss_phy, model.parameters(), retain_graph=True, allow_unused=True)
                    norm_phys = np.sqrt(sum(g.pow(2).sum().item() for g in g_phys if g is not None))

                    if norm_phys > 0:
                        target_lambda = norm_data / norm_phys
                        lambda_phy = (1 - alpha) * lambda_phy + alpha * target_lambda
                    
                    total_loss = loss_data + (lambda_phy * loss_phy)
                    
                    batch_grads_data.append(norm_data)
                    batch_grads_phys.append(norm_phys)
                else:
                    total_loss = loss_data

                total_loss.backward()
                optimizer.step()

            # Log Gradient Evidence
            if use_physics:
                avg_g_data = np.mean(batch_grads_data)
                avg_g_phys = np.mean(batch_grads_phys)
                gradient_evidence.append({
                    "fold": fold+1, "epoch": epoch+1, 
                    "avg_grad_data": avg_g_data, "avg_grad_phys": avg_g_phys,
                    "ratio": avg_g_data/avg_g_phys if avg_g_phys > 0 else 0
                })

            # Validation Loop
            model.eval()
            val_errs = []
            with torch.no_grad():
                for xb, _, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    t0_val = yb[:, :, 0]
                    y_p = model(xb, t0_val)[:, :, 1:]
                    y_t = yb[:, :, 1:]
                    val_errs.append((y_p - y_t).cpu().numpy())
            
            # Metric Calculation
            flat_errors = np.concatenate(val_errs)
            val_rmse = np.sqrt(np.mean(flat_errors**2))
            val_mae = np.mean(np.abs(flat_errors))

            print(f"Epoch {epoch+1:02d} | Val RMSE: {val_rmse:.4f}°C | Val MAE: {val_mae:.4f}°C")
            scheduler.step(val_rmse**2) # Step scheduler based on MSE

            # Early Stopping and Model Saving
            if val_rmse < best_rmse:
                best_rmse, best_mae = val_rmse, val_mae
                epochs_no_improve = 0
                model_path = f"results/saved_{exp_type.lower()}/best_model_fold_{fold+1}.pt"
                
                torch.save({
                    'fold': fold + 1,
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'rmse': best_rmse
                }, model_path)
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= CONFIG["EARLY_STOP_PATIENCE"]:
                print(f"Early stopping triggered.")
                break 
        
        fold_rmses.append(best_rmse)
        fold_maes.append(best_mae)

    # Export gradient logs for analysis
    if use_physics:
        pd.DataFrame(gradient_evidence).to_csv("results/gradient_dominance_proof.csv", index=False)
        
    return fold_rmses, fold_maes

# --------------------------- Main Loop ---------------------------
if __name__ == "__main__":
    USE_PHYSICS = True  # Toggle between PINN and FNN

    # 1. Load Data
    df = pd.read_csv("data/processed/dataset.csv")
    
    # 2. Preprocess & Feature Engineering
    df_proc, input_cols = preprocess_pinn(df)
    
    # 3. Create Windows & Tensors
    X, P, Y, groups = prepare_pinn_tensors(df_proc, input_cols)

    # 4. Run Cross-Validation
    rmses, maes = run_cv_experiment(X, P, Y, groups, use_physics=USE_PHYSICS)

    # 5. Compile & Save Results Summary
    results_df = pd.DataFrame({
        "fold": list(range(1, len(rmses) + 1)) + ["Average"],
        "rmse": rmses + [np.mean(rmses)],
        "mae": maes + [np.mean(maes)]
    })

    filename = "pinn_benchmark.csv" if USE_PHYSICS else "fnn_benchmark.csv"
    results_df.to_csv(f"results/{filename}", index=False)
    
    print(f"\n--- {USE_PHYSICS and 'PINN' or 'FNN'} Training Complete ---")
    print(results_df.tail(1))