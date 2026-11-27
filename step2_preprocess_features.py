import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.fft import rfft
from step1_load_inspect import discover_trips, ACC_COLS, GPS_COLS, DATASET_ROOT

FS = 20.0
WINDOW_SEC = 3.0
OVERLAP = 0.5

def lowpass_filter(data, cutoff=3.0, fs=20.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, data, axis=0)

def compute_curvature(df):
    heading_rad = np.deg2rad(df["course"].values)
    d_heading = np.gradient(np.unwrap(heading_rad)) * FS
    speed_ms = np.maximum(df["speed_kmh"].values / 3.6, 1.0)
    return np.clip(np.abs(d_heading) / speed_ms, 0.0, 0.5)

def process_trip(row):
    if row["behavior"] == "DROWSY":
        return pd.DataFrame()

    acc = pd.read_csv(row["acc_path"], sep=r"\s+", names=ACC_COLS).drop_duplicates("timestamp").sort_values("timestamp")
    gps = pd.read_csv(row["gps_path"], sep=r"\s+", names=GPS_COLS).drop_duplicates("timestamp").sort_values("timestamp")

    t_start = max(acc["timestamp"].min(), gps["timestamp"].min())
    t_end = min(acc["timestamp"].max(), gps["timestamp"].max())
    if t_end - t_start < 10.0:
        return pd.DataFrame()

    t_grid = np.arange(t_start, t_end, 1.0 / FS)
    df = pd.DataFrame({"timestamp": t_grid})

    for col in ["acc_x_kf", "acc_y_kf", "acc_z_kf", "roll", "pitch", "yaw"]:
        df[col] = np.interp(t_grid, acc["timestamp"], acc[col])

    df[["acc_x", "acc_y", "acc_z"]] = lowpass_filter(df[["acc_x_kf", "acc_y_kf", "acc_z_kf"]].values)
    df["yaw_rate"] = np.gradient(np.unwrap(np.deg2rad(df["yaw"]))) * FS

    for col in ["speed_kmh", "lat", "lon", "course"]:
        df[col] = np.interp(t_grid, gps["timestamp"], gps[col])

    # Context features
    df["curvature"] = compute_curvature(df)
    df["is_motorway"] = 1 if row["road_type"] == "MOTORWAY" else 0
    speed_limit = 120.0 if row["road_type"] == "MOTORWAY" else 90.0
    df["speed_excess"] = np.maximum(0.0, df["speed_kmh"] - speed_limit)

    # Short-term (15s = 300 samples) vs Long-term (60s = 1200 samples) driving history
    inst_vol = df["acc_x"].rolling(60, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(60, min_periods=1).std().fillna(0.0)
    med_vol = df["acc_x"].rolling(300, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(300, min_periods=1).std().fillna(0.0)
    long_vol = df["acc_x"].rolling(1200, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(1200, min_periods=1).std().fillna(0.0)

    df["prev_volatility"] = med_vol
    df["long_volatility"] = long_vol
    # Spike ratio: high in Emergency (sudden spike out of calm driving), lower in sustained Aggressive
    df["spike_ratio"] = inst_vol / (long_vol + 1e-3)
    df["speed_std_15s"] = df["speed_kmh"].rolling(300, min_periods=1).std().fillna(0.0)

    win_size = int(WINDOW_SEC * FS)
    step_size = int(win_size * (1.0 - OVERLAP))

    records = []
    for start in range(0, len(df) - win_size, step_size):
        w = df.iloc[start : start + win_size]
        ax, ay, az = w["acc_x"].values, w["acc_y"].values, w["acc_z"].values
        mag = np.sqrt(ax**2 + ay**2 + az**2)

        jerk_x = np.diff(ax) * FS
        jerk_y = np.diff(ay) * FS
        fft_vals = np.abs(rfft(mag - np.mean(mag)))
        spec_energy = np.sum(fft_vals**2) / len(fft_vals)

        max_accel = np.max(ax)
        min_brake = np.min(ax)
        max_lat = np.max(np.abs(ay))
        mean_speed = np.mean(w["speed_kmh"])
        mean_excess = np.mean(w["speed_excess"])

        if min_brake < -0.15:
            event_type = "Harsh_Braking"
        elif max_accel > 0.14:
            event_type = "Sudden_Accel"
        elif max_lat > 0.20:
            event_type = "Aggressive_Cornering"
        elif mean_excess > 5.0:
            event_type = "Speeding"
        else:
            event_type = "Normal_Driving"

        if event_type == "Normal_Driving":
            context_label = "Safe"
        elif row["behavior"] == "NORMAL":
            context_label = "Emergency_Manoeuvre"
        else:
            context_label = "Aggressive_Driving"

        records.append({
            "driver": row["driver"],
            "trip": row["trip_folder"],
            "trip_behavior": row["behavior"],
            "road_type": row["road_type"],
            "timestamp": round(w["timestamp"].iloc[0], 2),
            "lat": w["lat"].mean(),
            "lon": w["lon"].mean(),
            "ax_mean": np.mean(ax), "ax_std": np.std(ax), "ax_max": max_accel, "ax_min": min_brake,
            "ay_mean": np.mean(ay), "ay_std": np.std(ay), "ay_abs_max": max_lat,
            "mag_std": np.std(mag), "mag_peak": np.max(mag),
            "jerk_x_max": np.max(np.abs(jerk_x)), "jerk_y_max": np.max(np.abs(jerk_y)),
            "yaw_rate_max": np.max(np.abs(w["yaw_rate"])),
            "spec_energy": spec_energy,
            "speed_kmh": mean_speed,
            "speed_excess": mean_excess,
            "speed_std_15s": w["speed_std_15s"].mean(),
            "curvature": w["curvature"].mean(),
            "is_motorway": w["is_motorway"].iloc[0],
            "prev_volatility": w["prev_volatility"].iloc[0],
            "long_volatility": w["long_volatility"].iloc[0],
            "spike_ratio": w["spike_ratio"].mean(),
            "event_type": event_type,
            "context_label": context_label
        })
    return pd.DataFrame(records)

if __name__ == "__main__":
    trips_df = discover_trips(DATASET_ROOT)
    dataset = pd.concat([process_trip(r) for _, r in trips_df.iterrows()], ignore_index=True)
    dataset.to_csv("uah_processed_windows.csv", index=False)
    print("Updated uah_processed_windows.csv saved:", dataset.shape)