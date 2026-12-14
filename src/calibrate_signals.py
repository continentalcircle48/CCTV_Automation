# calibrate_signals.py
import pandas as pd
import sys

if len(sys.argv) < 2:
    print("Usage: python src/calibrate_signals.py logs/VIRAT_S_000002.csv")
    sys.exit(1)

df = pd.read_csv(sys.argv[1])  # e.g. logs/your_clip.csv

print("Calibration Summary for:", sys.argv[1])
for col in ["raw_aspect_var", "raw_frame_diff", "s_displacement"]:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].describe(percentiles=[.5, .75, .9, .95, .99]))
    else:
        print(f"\n{col} - Not found in CSV")
