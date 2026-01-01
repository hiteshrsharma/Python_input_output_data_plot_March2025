import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d  # For better smoothing
import os

# Load the tensors
input_folder = r"C:\Users\hkumar\Desktop\LSTM\Prepared_Data"
input_tensor = np.load(os.path.join(input_folder, "input_tensor_updated.npy"))
output_tensor = np.load(os.path.join(input_folder, "output_tensor_updated.npy"))

# Create folders for saving plots
input_plot_folder = os.path.join(input_folder, "Input_Plots")
output_plot_folder = os.path.join(input_folder, "Output_Plots")
os.makedirs(input_plot_folder, exist_ok=True)
os.makedirs(output_plot_folder, exist_ok=True)

# Apply transformations to input features
for trial_idx in range(input_tensor.shape[0]):
    if input_tensor[trial_idx, 0, 0] <= 0.12:
        input_tensor[trial_idx, :, 0] *= -1
    if input_tensor[trial_idx, 27, 1] < 0:
        input_tensor[trial_idx, :, 1] *= -1
    if input_tensor[trial_idx, 9, 2] < 0:
        input_tensor[trial_idx, :, 2] *= -1
    if input_tensor[trial_idx, 0, 3] < 0:
        input_tensor[trial_idx, :, 3] += 0.4
    if input_tensor[trial_idx, 0, 4] <= 0.8:
        input_tensor[trial_idx, :, 4] += 0.3
    if input_tensor[trial_idx, 0, 5] <= 0.1:
        input_tensor[trial_idx, :, 5] += 0.2
    if input_tensor[trial_idx, 0, 6] <= 0.2:
        input_tensor[trial_idx, :, 6] *= -1
    if input_tensor[trial_idx, 27, 7] < 0:
        input_tensor[trial_idx, :, 7] *= -1
    if input_tensor[trial_idx, 0, 12] <= 0.3:
        input_tensor[trial_idx, :, 12] *= -1
    if input_tensor[trial_idx, 26, 13] < 0:
        input_tensor[trial_idx, :, 13] *= -1
    if input_tensor[trial_idx, 27, 19] <= -0.0578:
        input_tensor[trial_idx, :, 19] *= -1
    if input_tensor[trial_idx, 80, 20] <= -0.109:
        input_tensor[trial_idx, :, 20] *= -1

# Apply transformations to output features
for trial_idx in range(output_tensor.shape[0]):
    for feat_idx in [0,1,2,3,4,5,6,7]:
        if np.all(output_tensor[trial_idx, :, feat_idx] == 0):
            non_zero_trials = output_tensor[~np.all(output_tensor[:, :, feat_idx] == 0, axis=1), :, feat_idx]
            if len(non_zero_trials) > 0:
                output_tensor[trial_idx, :, feat_idx] = np.mean(non_zero_trials, axis=0)
    if output_tensor[trial_idx, 0, 6] <= 0.4:
        output_tensor[trial_idx, :, 6] += 0.7
    if output_tensor[trial_idx, 16, 8] < 0:
        output_tensor[trial_idx, :, 8] *= -1
    if output_tensor[trial_idx, 18, 11] < 0:
        output_tensor[trial_idx, :, 11] *= -1

input_feature_names = [f"Input_Feature_{i+1}" for i in range(input_tensor.shape[2])]
output_feature_names = [
    "GRF_X", "GRF_Y", "GRF_Z", 
    "Torque_X", "Torque_Y", "Torque_Z", 
    "CoP_X", "CoP_Y", 
    "Hip_Moment_X", "Hip_Moment_Y", 
    "Knee_Moment_X", "Ankle_Moment_X", "Ankle_Moment_Y"
]

base_excluded_trials = list(range(6)) + [8,10,11]
input_feature_exclusions = {
    "Input_Feature_1": [580],
    "Input_Feature_2": [397,452],
    "Input_Feature_3": [491],
    "Input_Feature_6": [534,75,91,93,394],
    "Input_Feature_7": [287,298,302],
    "Input_Feature_8": [55,56,58,61,204,206,554],
    "Input_Feature_13": [62,311,563,564,565],
    "Input_Feature_15": [538],
    "Input_Feature_20": [564],
    "Input_Feature_21": [24,77]
}
output_feature_exclusions = {
    "Torque_X": [302, 25],
    "Torque_Y": [283],
    "Torque_Z": [25, 27, 82],
    "Hip_Moment_X": [104,293,329,354,356,556],
    "Hip_Moment_Y": [131,118,12,321,83,186,39,571,207],
    "Knee_Moment_X": [110,116,122,152,207,272],
    "Ankle_Moment_X": [75,13,110,412,443,94,372,95,575,573,205,569,582,207,300,95,87,301],
    "Ankle_Moment_Y": [101,345,369,424,108]
}

def filter_extreme_trials(tensor, feature_idx, min_val, max_val):
    return [
        idx for idx in range(tensor.shape[0])
        if not (np.any(tensor[idx,:,feature_idx] <= min_val) or np.any(tensor[idx,:,feature_idx] >= max_val))
    ]

def save_plots_with_average(tensor, feature_names, plot_type, save_folder):
    for feat_idx, feat_name in enumerate(feature_names):
        fig, ax = plt.subplots(figsize=(12,6))
        time_points = np.arange(tensor.shape[1])
        
        valid_trials = [i for i in range(tensor.shape[0]) if i not in base_excluded_trials]
        
        # Exclusions
        if plot_type == "Input" and feat_name in input_feature_exclusions:
            valid_trials = [i for i in valid_trials if i not in input_feature_exclusions[feat_name]]
        elif plot_type == "Output":
            if feat_name in output_feature_exclusions:
                valid_trials = [i for i in valid_trials if i not in output_feature_exclusions[feat_name]]
            if feat_name == "Hip_Moment_X":
                valid_trials = filter_extreme_trials(tensor, feat_idx, -150, 150)
            elif feat_name == "Hip_Moment_Y":
                valid_trials = filter_extreme_trials(tensor, feat_idx, -100, 100)
            elif feat_name == "Ankle_Moment_X":
                valid_trials = filter_extreme_trials(tensor, feat_idx, -180, 180)
            elif feat_name == "Ankle_Moment_Y":
                valid_trials = filter_extreme_trials(tensor, feat_idx, -np.inf, 25)
            valid_trials = [i for i in valid_trials if i not in base_excluded_trials]
            if feat_name in output_feature_exclusions:
                valid_trials = [i for i in valid_trials if i not in output_feature_exclusions[feat_name]]
        
        if valid_trials:
            # Get all data for current feature
            all_data = tensor[valid_trials,:,feat_idx]
            
            # Calculate percentiles (5th and 95th) for smoother range
            lower_bound = np.percentile(all_data, 5, axis=0)
            upper_bound = np.percentile(all_data, 95, axis=0)
            
            # Apply Gaussian smoothing
            sigma = 2  # Smoothing factor
            smooth_lower = gaussian_filter1d(lower_bound, sigma=sigma)
            smooth_upper = gaussian_filter1d(upper_bound, sigma=sigma)
            
            # Plot the smoothed range (light green)
            ax.fill_between(time_points, smooth_lower, smooth_upper, 
                          color='lightgreen', alpha=0.4, label='5-95% Range')
            
            # Calculate and plot smoothed average
            avg = np.mean(all_data, axis=0)
            smooth_avg = gaussian_filter1d(avg, sigma=sigma)
            ax.plot(time_points, smooth_avg, color='darkgreen', 
                   linewidth=2.5, label='Average')
        
        ax.set_title(f"{plot_type} Feature: {feat_name}")
        ax.set_xlabel("Time (normalized)")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Save figure
        save_path = os.path.join(save_folder, f"{feat_name}.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

# Save plots
print("Saving INPUT feature plots...")
save_plots_with_average(input_tensor, input_feature_names, "Input", input_plot_folder)

print("Saving OUTPUT feature plots...")
save_plots_with_average(output_tensor, output_feature_names, "Output", output_plot_folder)

print("All plots saved successfully.")