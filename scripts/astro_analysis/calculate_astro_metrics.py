
import os
import numpy as np
import json
import glob

def calculate_metrics(pred, true):
    # Ensure shapes match
    assert pred.shape == true.shape, f"Shape mismatch: {pred.shape} vs {true.shape}"
    
    # Residuals
    residuals = pred - true
    
    # 1. MAE
    mae = np.mean(np.abs(residuals))
    
    # 2. Bias (Mean Residual)
    bias = np.mean(residuals)
    
    # 3. Scatter (Std of Residuals)
    scatter = np.std(residuals)
    
    return float(mae), float(bias), float(scatter)

def main():
    # Define model result directories
    # Using glob patterns to match the long folder names robustly
    base_dir = "results"
    
    # Map friendly name to glob pattern
    model_patterns = {
        "ChronoMixer": "*ChronoMixer*",
        "DLinear": "*DLinear*",
        "PatchTST": "*PatchTST*",
        "TimeXer": "*TimeXer*"
    }
    
    var_names = ['Teff', 'logg', 'FeH', 'CFe']
    final_results = {}

    for model_name, pattern in model_patterns.items():
        # Find the specific directory
        search_path = os.path.join(base_dir, pattern)
        matching_dirs = glob.glob(search_path)
        
        if not matching_dirs:
            print(f"Warning: No directory found for {model_name} with pattern {pattern}")
            continue
            
        # If multiple, take the most recent one (or just the first one if unique)
        # Assuming unique for now based on 'itr 1' setting
        target_dir = matching_dirs[0] 
        print(f"Processing {model_name} from: {target_dir}")
        
        pred_path = os.path.join(target_dir, "pred.npy")
        true_path = os.path.join(target_dir, "true.npy")
        
        if not os.path.exists(pred_path) or not os.path.exists(true_path):
            print(f"Error: Missing pred.npy or true.npy in {target_dir}")
            continue
            
        preds = np.load(pred_path)
        trues = np.load(true_path)
        
        # Squeeze if necessary (some models output [B, 4, 1] or similar)
        if preds.ndim == 3 and preds.shape[-1] == 1:
            preds = preds.squeeze(-1)
        if trues.ndim == 3 and trues.shape[-1] == 1:
            trues = trues.squeeze(-1)
            
        # Ensure shape [N, 4]
        if preds.shape != trues.shape:
             print(f"Shape mismatch after squeeze for {model_name}: {preds.shape} vs {trues.shape}")
             # Attempt to align if one is (N, 4) and other is (N, 4, 1) or similar scenarios
             # But usually squeeze handles it.
        
        model_metrics = {}
        for i, var in enumerate(var_names):
            if i >= preds.shape[1]:
                break
                
            mae, bias, scatter = calculate_metrics(preds[:, i], trues[:, i])
            model_metrics[var] = {
                "MAE": mae,
                "Bias": bias,
                "Scatter": scatter
            }
            print(f"  {var}: MAE={mae:.4f}, Bias={bias:.4f}, Scatter={scatter:.4f}")
            
        final_results[model_name] = model_metrics

    # Save to JSON
    output_file = "astro_metrics.json"
    with open(output_file, 'w') as f:
        json.dump(final_results, f, indent=4)
        
    print(f"\nAll metrics saved to {output_file}")

if __name__ == "__main__":
    main()
