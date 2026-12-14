import os
import sys

# Ensure src is in the python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.main import process_video, RAW_VIDEOS_DIR

# --- Configuration grid ---
MODELS = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"]

# List of dicts with classification hyperparameters
CLASSIFIER_CONFIGS = [
    {
        "name": "balanced_th0.15",
        "w_disp": 0.50,
        "w_aspect": 0.25,
        "w_diff": 0.25,
        "active_thresh": 0.15,
        "ema_alpha": 0.50
    },
    {
        "name": "displacement_heavy_th0.15",
        "w_disp": 0.70,
        "w_aspect": 0.15,
        "w_diff": 0.15,
        "active_thresh": 0.15,
        "ema_alpha": 0.50
    },
    {
        "name": "in_place_heavy_th0.15",
        "w_disp": 0.20,
        "w_aspect": 0.20,
        "w_diff": 0.60,
        "active_thresh": 0.15,
        "ema_alpha": 0.50
    },
    {
        "name": "balanced_th0.30",
        "w_disp": 0.50,
        "w_aspect": 0.25,
        "w_diff": 0.25,
        "active_thresh": 0.30,
        "ema_alpha": 0.50
    }
]

def run_experiments():
    if not os.path.exists(RAW_VIDEOS_DIR):
        print(f"Directory {RAW_VIDEOS_DIR} does not exist. Please place your raw videos there.")
        return
    
    video_files = [f for f in os.listdir(RAW_VIDEOS_DIR) if f.lower().endswith(".mp4")]
    if not video_files:
        print(f"No .mp4 files found in {RAW_VIDEOS_DIR}.")
        return

    # Sort files by size to test the smallest one first
    video_files.sort(key=lambda x: os.path.getsize(os.path.join(RAW_VIDEOS_DIR, x)))

    # To keep experiment time reasonable, just test the smallest video initially
    # Remove the slice [:1] if you want to test on ALL videos
    test_videos = video_files[:1]
    
    print(f"Starting experiments on {len(test_videos)} video(s): {test_videos}")
    print(f"Total configurations to test: {len(MODELS) * len(CLASSIFIER_CONFIGS)}")
    
    for model in MODELS:
        # Use local weights under models/weights/ if present, otherwise let Ultralytics download
        local_weights = os.path.join(BASE_DIR, "models", "weights", model)
        model_name_for_ultralytics = local_weights if os.path.exists(local_weights) else model
        
        # We will use just the model basename for folder names
        model_basename = os.path.splitext(model)[0]

        for config in CLASSIFIER_CONFIGS:
            experiment_name = f"{model_basename}_{config['name']}"
            
            # Setup isolated directories for this experiment
            out_dir = os.path.join(BASE_DIR, "data", "processed_videos", experiment_name)
            log_dir = os.path.join(BASE_DIR, "logs", experiment_name)
            
            os.makedirs(out_dir, exist_ok=True)
            os.makedirs(log_dir, exist_ok=True)
            
            print(f"\n============================================================")
            print(f"  RUNNING EXPERIMENT: {experiment_name}")
            print(f"============================================================")
            
            for video_file in test_videos:
                input_path = os.path.join(RAW_VIDEOS_DIR, video_file)
                process_video(
                    input_video_path=input_path,
                    filename=video_file,
                    model_path=model_name_for_ultralytics, 
                    out_dir=out_dir,
                    log_dir=log_dir,
                    w_disp=config["w_disp"],
                    w_aspect=config["w_aspect"],
                    w_diff=config["w_diff"],
                    active_thresh=config["active_thresh"],
                    ema_alpha=config["ema_alpha"]
                )

if __name__ == "__main__":
    run_experiments()
