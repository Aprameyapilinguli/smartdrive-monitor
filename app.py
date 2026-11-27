import os
import io
import glob
import zipfile
import joblib
import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal import butter, filtfilt
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# --- SIGNAL PROCESSING & CONSTANTS (SELF-CONTAINED) ---
FS = 20.0
WINDOW_SEC = 3.0
OVERLAP = 0.5

def lowpass_filter(data, cutoff=3.0, fs=FS, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, data, axis=0)

def compute_curvature(df):
    course_rad = np.deg2rad(df["course"].values)
    dcourse = np.unwrap(course_rad)
    yaw_gps = np.gradient(dcourse) * FS
    speed_ms = np.maximum(df["speed_kmh"].values / 3.6, 1.0)
    return np.clip(np.abs(yaw_gps) / speed_ms, 0.0, 0.5)

# --- MODEL & STATE SETUP ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "context_rf_model.joblib")
DEMO_DIR = os.path.join(BASE_DIR, "motorola_demo")

bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
FEATURES = bundle["features"]
CLASSES = bundle["classes"]

LIVE_STATE = {
    "ewma_risk": 8.0,
    "score_history": [92.0],
    "vol_history": [],
    "sim_step": 0,
    "event_counts": {"Harsh_Braking": 0, "Sudden_Accel": 0, "Aggressive_Cornering": 0, "Speeding": 0}
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <meta name="theme-color" content="#0284c7">
  <meta name="mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <link rel="manifest" href="/manifest.json">
  <title>SmartDrive Telemetry Dashboard</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #0b1120; color: #f8fafc; padding: 12px; }
    .header { text-align: center; margin-bottom: 10px; }
    .header h2 { margin: 0; font-size: 1.2rem; color: #38bdf8; }
    .header p { margin: 2px 0 0; font-size: 0.78rem; color: #94a3b8; }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .tab-btn { flex: 1; padding: 10px; border: none; border-radius: 10px; background: #1e293b; color: #cbd5e1; font-weight: 700; font-size: 0.85rem; cursor: pointer; }
    .tab-btn.active { background: #0284c7; color: white; }
    .card { background: #1e293b; border-radius: 14px; padding: 14px; margin-bottom: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.35); }
    .sec-title { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #38bdf8; letter-spacing: 0.05em; margin: 0 0 8px; }
    .top-score-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .score-ring { width: 115px; height: 115px; flex-shrink: 0; border-radius: 50%; display: flex; flex-direction: column; align-items: center; justify-content: center; border: 8px solid #22c55e; transition: border-color 0.3s; }
    .score-val { font-size: 2.1rem; font-weight: 800; line-height: 1; }
    .score-lbl { font-size: 0.65rem; color: #94a3b8; margin-top: 3px; text-transform: uppercase; }
    .score-meta { flex: 1; }
    .badge { display: inline-block; padding: 5px 10px; border-radius: 16px; font-weight: 700; font-size: 0.8rem; }
    .safe { background: rgba(34,197,94,0.2); color: #4ade80; }
    .emg  { background: rgba(245,158,11,0.2); color: #fbbf24; }
    .agg  { background: rgba(239,68,68,0.2); color: #f87171; }
    .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
    .stat-box { background: #0f172a; padding: 8px 6px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
    .stat-num { font-size: 1.05rem; font-weight: 800; color: #f8fafc; }
    .stat-name { font-size: 0.65rem; color: #94a3b8; margin-top: 2px; }
    .ev-box { background: #0f172a; padding: 8px 4px; border-radius: 10px; text-align: center; border-bottom: 3px solid #38bdf8; }
    .ev-num { font-size: 1.15rem; font-weight: 800; color: #fbbf24; }
    .ev-lbl { font-size: 0.62rem; color: #cbd5e1; margin-top: 2px; }
    .btn-row { display: flex; gap: 8px; margin-top: 8px; }
    .btn-primary { flex: 1; padding: 12px; border: none; border-radius: 10px; background: #22c55e; color: #052e16; font-size: 0.9rem; font-weight: 800; cursor: pointer; }
    .btn-sim { flex: 1; padding: 12px; border: none; border-radius: 10px; background: #38bdf8; color: #082f49; font-size: 0.9rem; font-weight: 800; cursor: pointer; }
    .btn-stop { background: #ef4444 !important; color: white !important; }
    .log-list { max-height: 165px; overflow-y: auto; font-size: 0.75rem; background: #0f172a; border-radius: 10px; padding: 8px; }
    .log-item { padding: 5px 6px; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; }
    #map { height: 230px; border-radius: 12px; margin-top: 10px; }
    .hidden { display: none; }
    input[type="file"] { width: 100%; padding: 8px; background: #0f172a; border-radius: 8px; color: #cbd5e1; margin-bottom: 8px; font-size: 0.8rem; }
  </style>
</head>
<body>
  <div class="header">
    <h2>SmartDrive Telemetry & Risk AI</h2>
    <p>Mobile Multimodal Driver Safety Monitor</p>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('live')">Live Monitor</button>
    <button class="tab-btn" onclick="switchTab('post')">Post-Trip Analysis</button>
  </div>

  <!-- TAB 1: LIVE TELEMETRY & SCORE -->
  <div id="tab-live">
    <div class="card">
      <div class="top-score-row">
        <div class="score-ring" id="scoreRing">
          <div class="score-val" id="currScore">92</div>
          <div class="score-lbl">Driver Score</div>
        </div>
        <div class="score-meta">
          <div id="stateBadge" class="badge safe">Safe Driving</div>
          <div style="font-size:0.78rem; color:#e2e8f0; margin-top:6px;" id="eventBadge">Event: Normal Cruising</div>
          <div style="font-size:0.74rem; color:#94a3b8; margin-top:4px;" id="dangerText">Danger: NO (Safe)</div>
          <div style="font-size:0.74rem; color:#38bdf8; margin-top:4px;">Prev Score: <b id="prevScore">92.0</b> (<span id="scoreDelta">+0.0</span>)</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="sec-title">Live Vehicle Telemetry</div>
      <div class="grid-3">
        <div class="stat-box">
          <div class="stat-num" id="elapsedTime">00:00</div>
          <div class="stat-name">Trip Time</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="speedVal">0.0 km/h</div>
          <div class="stat-name">Speed</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="riskVal">8.0</div>
          <div class="stat-name">Dynamic Risk</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="accelVal">+0.00 g</div>
          <div class="stat-name">Forward Accel</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="brakeVal">0.00 g</div>
          <div class="stat-name">Braking Force</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="cornerVal">0.00 g</div>
          <div class="stat-name">Cornering (Lat)</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="sec-title">Detected Unsafe Events (Session Count)</div>
      <div class="grid-4">
        <div class="ev-box"><div class="ev-num" id="cntBrake">0</div><div class="ev-lbl">Harsh Brake</div></div>
        <div class="ev-box"><div class="ev-num" id="cntAccel">0</div><div class="ev-lbl">Sudden Accel</div></div>
        <div class="ev-box"><div class="ev-num" id="cntCorner">0</div><div class="ev-lbl">Cornering</div></div>
        <div class="ev-box"><div class="ev-num" id="cntSpeed">0</div><div class="ev-lbl">Speeding</div></div>
      </div>
      <div class="btn-row">
        <button class="btn-primary" id="sensorBtn" onclick="toggleMode('sensor')">Phone Sensors</button>
        <button class="btn-sim" id="simBtn" onclick="toggleMode('sim')">Live Demo Drive</button>
      </div>
      <p id="sensorStatus" style="font-size:0.72rem; color:#94a3b8; text-align:center; margin:6px 0 0;">Tap <b>Phone Sensors</b> to stream live IMU & GPS, or <b>Live Demo Drive</b>.</p>
    </div>

    <div class="card">
      <div class="sec-title">Live Event & Danger Log</div>
      <div class="log-list" id="liveLog">
        <div class="log-item" style="color:#94a3b8;">Waiting to start monitoring...</div>
      </div>
    </div>
  </div>

  <!-- TAB 2: POST-DRIVE FULL TRIP REPORT -->
  <div id="tab-post" class="hidden">
    <div class="card">
      <div class="sec-title">Analyze Recorded Trip</div>
      <button class="btn-sim" style="width:100%; margin-bottom:8px;" onclick="loadServerDemo()">1-Click Load Sample Recording</button>
      <div style="text-align:center; font-size:0.72rem; color:#94a3b8; margin-bottom:6px;">— OR upload a Phyphox .zip file —</div>
      <input type="file" id="zipFile" accept=".zip">
      <button class="btn-primary" style="width:100%;" onclick="uploadZip()">Analyze Uploaded ZIP</button>
    </div>

    <div id="postResults" class="hidden">
      <div class="card">
        <div class="top-score-row">
          <div class="score-ring" id="postRing">
            <div class="score-val" id="postScore">--</div>
            <div class="score-lbl">Trip Score</div>
          </div>
          <div class="score-meta">
            <div style="font-size:0.8rem; color:#cbd5e1;">Duration: <b id="postDur">--</b></div>
            <div style="font-size:0.8rem; color:#cbd5e1; margin-top:3px;">Early Baseline: <b id="postEarly">--</b></div>
            <div style="font-size:0.8rem; color:#38bdf8; margin-top:3px;">Score Change: <b id="postDelta">--</b></div>
            <div style="font-size:0.8rem; color:#f87171; margin-top:3px;">Max Speed: <b id="postMaxSpd">--</b></div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="sec-title">Trip Event Breakdown</div>
        <div class="grid-4">
          <div class="ev-box"><div class="ev-num" id="pBrake">0</div><div class="ev-lbl">Harsh Brake</div></div>
          <div class="ev-box"><div class="ev-num" id="pAccel">0</div><div class="ev-lbl">Sudden Accel</div></div>
          <div class="ev-box"><div class="ev-num" id="pCorner">0</div><div class="ev-lbl">Cornering</div></div>
          <div class="ev-box"><div class="ev-num" id="pSpeed">0</div><div class="ev-lbl">Speeding</div></div>
        </div>
        <div class="grid-2" style="margin-top:8px;">
          <div class="stat-box"><div class="stat-num" id="postAggr">0</div><div class="stat-name">Aggressive Windows</div></div>
          <div class="stat-box"><div class="stat-num" id="postEmg">0</div><div class="stat-name">Emergency Windows</div></div>
        </div>
        <div id="map"></div>
      </div>

      <div class="card">
        <div class="sec-title">Window-by-Window Trip Log</div>
        <div class="log-list" id="postLog"></div>
      </div>
    </div>
  </div>

<script>
let activeMode = null;
let accBuf = [], gyroBuf = [];
let lastGrav = { x: 0, y: 0, z: 9.81 };
let gpsData = { lat: 12.3112, lon: 76.6134, speed_kmh: 0, course: 0 };
let intervalId = null, timerId = null, watchId = null;
let startTime = 0;

function switchTab(tab) {
  document.getElementById('tab-live').classList.toggle('hidden', tab !== 'live');
  document.getElementById('tab-post').classList.toggle('hidden', tab !== 'post');
  document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', (tab==='live' && i===0) || (tab==='post' && i===1)));
}

function formatTime(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, '0');
  const s = String(Math.floor(sec % 60)).padStart(2, '0');
  return `${m}:${s}`;
}

function handleMotion(e) {
  if (activeMode !== 'sensor') return;
  const lin = e.acceleration;
  const grav = e.accelerationIncludingGravity;
  const r = e.rotationRate;

  if (lin && lin.x !== null) {
    accBuf.push([lin.x, lin.y, lin.z || 0]);
  } else if (grav && grav.x !== null) {
    const alpha = 0.8;
    lastGrav.x = alpha * lastGrav.x + (1 - alpha) * grav.x;
    lastGrav.y = alpha * lastGrav.y + (1 - alpha) * grav.y;
    lastGrav.z = alpha * lastGrav.z + (1 - alpha) * grav.z;
    accBuf.push([grav.x - lastGrav.x, grav.y - lastGrav.y, grav.z - lastGrav.z]);
  }

  if (r && r.alpha !== null) {
    gyroBuf.push((r.alpha || 0) * Math.PI / 180.0);
  }
}

async function toggleMode(mode) {
  const sensorBtn = document.getElementById('sensorBtn');
  const simBtn = document.getElementById('simBtn');

  if (activeMode) {
    activeMode = null;
    sensorBtn.textContent = "Phone Sensors"; sensorBtn.classList.remove("btn-stop");
    simBtn.textContent = "Live Demo Drive"; simBtn.classList.remove("btn-stop");
    document.getElementById('sensorStatus').textContent = "Monitoring stopped.";
    window.removeEventListener('devicemotion', handleMotion);
    if (watchId) navigator.geolocation.clearWatch(watchId);
    clearInterval(intervalId); clearInterval(timerId);
    return;
  }

  activeMode = mode;
  startTime = Date.now();
  accBuf = []; gyroBuf = [];
  document.getElementById('liveLog').innerHTML = "";
  await fetch('/api/reset_live', { method: 'POST' });

  if (mode === 'sensor') {
    if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
      await DeviceMotionEvent.requestPermission();
    }
    sensorBtn.textContent = "Stop Sensors"; sensorBtn.classList.add("btn-stop");
    document.getElementById('sensorStatus').textContent = "Connecting to Phone Accelerometer, Gyroscope & GPS...";
    window.addEventListener('devicemotion', handleMotion);

    if (navigator.geolocation) {
      watchId = navigator.geolocation.watchPosition(pos => {
        gpsData.lat = pos.coords.latitude;
        gpsData.lon = pos.coords.longitude;
        gpsData.speed_kmh = (pos.coords.speed || 0) * 3.6;
        gpsData.course = pos.coords.heading || 0;
      }, err => {
        document.getElementById('sensorStatus').textContent = "GPS Notice: " + err.message;
      }, { enableHighAccuracy: true, maximumAge: 500 });
    }
  } else {
    simBtn.textContent = "Stop Demo"; simBtn.classList.add("btn-stop");
    document.getElementById('sensorStatus').textContent = "Running Live Simulated Drive...";
  }

  timerId = setInterval(() => {
    document.getElementById('elapsedTime').textContent = formatTime((Date.now() - startTime) / 1000);
  }, 500);

  intervalId = setInterval(sendWindow, 1500);
}

async function sendWindow() {
  const elapsed = (Date.now() - startTime) / 1000;
  const sampleCount = accBuf.length;
  let payload = { mode: activeMode, acc: accBuf, gyro: gyroBuf, gps: gpsData, elapsed: elapsed };
  accBuf = []; gyroBuf = [];

  const res = await fetch('/api/live_predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  });
  const d = await res.json();

  if (activeMode === 'sensor') {
    if (sampleCount > 0) {
      document.getElementById('sensorStatus').textContent = `Live Hardware Active • ${sampleCount} IMU samples/window • GPS Locked`;
    } else {
      document.getElementById('sensorStatus').textContent = "0 IMU samples — ensure location/motion permission is granted";
    }
  }

  document.getElementById('currScore').textContent = Math.round(d.current_score);
  document.getElementById('prevScore').textContent = d.previous_score.toFixed(1);
  document.getElementById('scoreDelta').textContent = (d.delta >= 0 ? "+" : "") + d.delta.toFixed(1);
  document.getElementById('riskVal').textContent = d.dynamic_risk.toFixed(1);
  document.getElementById('speedVal').textContent = d.speed_kmh.toFixed(1) + " km/h";
  document.getElementById('accelVal').textContent = "+" + d.forward_accel_g.toFixed(2) + " g";
  document.getElementById('brakeVal').textContent = d.braking_g.toFixed(2) + " g";
  document.getElementById('cornerVal').textContent = d.cornering_g.toFixed(2) + " g";

  document.getElementById('cntBrake').textContent = d.counts.Harsh_Braking;
  document.getElementById('cntAccel').textContent = d.counts.Sudden_Accel;
  document.getElementById('cntCorner').textContent = d.counts.Aggressive_Cornering;
  document.getElementById('cntSpeed').textContent = d.counts.Speeding;

  document.getElementById('eventBadge').textContent = "Event: " + d.event.replace("_", " ");
  document.getElementById('dangerText').textContent = "Danger: " + d.verdict;

  const ring = document.getElementById('scoreRing');
  const badge = document.getElementById('stateBadge');
  badge.textContent = d.state.replace("_", " ");
  badge.className = "badge " + (d.state === "Safe" ? "safe" : (d.state === "Emergency_Manoeuvre" ? "emg" : "agg"));
  ring.style.borderColor = d.current_score >= 75 ? "#22c55e" : (d.current_score >= 45 ? "#f59e0b" : "#ef4444");

  const logBox = document.getElementById('liveLog');
  const col = d.state === "Safe" ? "#4ade80" : (d.state === "Emergency_Manoeuvre" ? "#fbbf24" : "#f87171");
  logBox.innerHTML = `<div class="log-item"><span><b>${formatTime(elapsed)}</b> • ${d.event.replace("_"," ")} (${d.speed_kmh.toFixed(1)} km/h)</span><span style="color:${col};font-weight:700;">Score ${Math.round(d.current_score)}</span></div>` + logBox.innerHTML;
}

let leafletMap = null;
function renderPostResults(d) {
  if (d.error) return alert(d.error);
  document.getElementById('postResults').classList.remove('hidden');
  document.getElementById('postScore').textContent = Math.round(d.trip_score);
  document.getElementById('postDur').textContent = d.duration_s + "s";
  document.getElementById('postEarly').textContent = d.early_score.toFixed(1);
  document.getElementById('postDelta').textContent = (d.delta >= 0 ? "+" : "") + d.delta.toFixed(1);
  document.getElementById('postMaxSpd').textContent = d.max_speed + " km/h";

  document.getElementById('pBrake').textContent = d.event_counts.Harsh_Braking || 0;
  document.getElementById('pAccel').textContent = d.event_counts.Sudden_Accel || 0;
  document.getElementById('pCorner').textContent = d.event_counts.Aggressive_Cornering || 0;
  document.getElementById('pSpeed').textContent = d.event_counts.Speeding || 0;
  document.getElementById('postAggr').textContent = d.aggr_count;
  document.getElementById('postEmg').textContent = d.emg_count;
  document.getElementById('postRing').style.borderColor = d.trip_score >= 75 ? "#22c55e" : (d.trip_score >= 45 ? "#f59e0b" : "#ef4444");

  const logEl = document.getElementById('postLog');
  logEl.innerHTML = d.points.map(p => {
    const col = p.risk < 25 ? '#4ade80' : (p.risk < 55 ? '#fbbf24' : '#f87171');
    return `<div class="log-item"><span><b>${p.t}s</b> • ${p.event.replace("_"," ")} | ${p.spd} km/h | Brake ${p.brk}g | Turn ${p.lat_g}g</span><span style="color:${col};font-weight:700;">${p.score}</span></div>`;
  }).join("");

  if (leafletMap) leafletMap.remove();
  leafletMap = L.map('map').setView([d.center_lat, d.center_lon], 18);
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}').addTo(leafletMap);
  d.points.forEach(p => {
    const col = p.risk < 25 ? '#22c55e' : (p.risk < 55 ? '#f59e0b' : '#ef4444');
    L.circleMarker([p.lat, p.lon], { radius: 6, color: col, fillOpacity: 0.85 })
      .bindPopup(`Time: ${p.t}s | Event: ${p.event}<br>Speed: ${p.spd} km/h | Brake: ${p.brk}g | Turn: ${p.lat_g}g<br>Score: ${p.score}`).addTo(leafletMap);
  });
}

async function loadServerDemo() {
  const res = await fetch('/api/analyze_server_demo');
  renderPostResults(await res.json());
}

async function uploadZip() {
  const fileInput = document.getElementById('zipFile');
  if (!fileInput.files.length) return alert("Please choose a Phyphox .zip file first.");
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  const res = await fetch('/api/analyze_zip', { method: 'POST', body: formData });
  renderPostResults(await res.json());
}
</script>
</body>
</html>
"""

def classify_event(ax_max, ax_min, ay_abs_max, speed_excess):
    if ax_min < -0.15:
        return "Harsh_Braking"
    elif ax_max > 0.14:
        return "Sudden_Accel"
    elif ay_abs_max > 0.20:
        return "Aggressive_Cornering"
    elif speed_excess > 5.0:
        return "Speeding"
    return "Normal_Cruising"

def process_phyphox_dataframes(acc, gyro, loc):
    t_col = acc.columns[0]
    t_start = max(acc[t_col].min(), gyro[t_col].min(), loc[t_col].min())
    t_end = min(acc[t_col].max(), gyro[t_col].max(), loc[t_col].max())
    t_grid = np.arange(t_start, t_end, 1.0 / FS)
    df = pd.DataFrame({"timestamp": t_grid})

    df["acc_x"] = np.interp(t_grid, acc[t_col], acc.iloc[:, 1]) / 9.81
    df["acc_y"] = np.interp(t_grid, acc[t_col], acc.iloc[:, 2]) / 9.81
    df["acc_z"] = np.interp(t_grid, acc[t_col], acc.iloc[:, 3]) / 9.81
    df[["acc_x", "acc_y", "acc_z"]] = lowpass_filter(df[["acc_x", "acc_y", "acc_z"]].values)
    df["yaw_rate"] = np.interp(t_grid, gyro[t_col], gyro.iloc[:, 3])
    df["lat"] = np.interp(t_grid, loc[t_col], loc["Latitude (°)"].bfill().ffill())
    df["lon"] = np.interp(t_grid, loc[t_col], loc["Longitude (°)"].bfill().ffill())
    df["speed_kmh"] = np.interp(t_grid, loc[t_col], loc["Velocity (m/s)"].bfill().fillna(0)) * 3.6
    df["course"] = np.interp(t_grid, loc[t_col], loc["Direction (°)"].bfill().fillna(0))
    df["curvature"] = compute_curvature(df)
    df["is_motorway"] = 0
    df["speed_excess"] = np.maximum(0.0, df["speed_kmh"] - 50.0)

    inst_vol = df["acc_x"].rolling(60, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(60, min_periods=1).std().fillna(0.0)
    med_vol = df["acc_x"].rolling(300, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(300, min_periods=1).std().fillna(0.0)
    long_vol = df["acc_x"].rolling(1200, min_periods=1).std().fillna(0.0) + df["acc_y"].rolling(1200, min_periods=1).std().fillna(0.0)
    df["prev_volatility"], df["long_volatility"] = med_vol, long_vol
    df["spike_ratio"] = inst_vol / (long_vol + 1e-3)
    df["speed_std_15s"] = df["speed_kmh"].rolling(300, min_periods=1).std().fillna(0.0)

    win_size = int(WINDOW_SEC * FS)
    step_size = int(win_size * (1.0 - OVERLAP))
    records = []
    for start in range(0, len(df) - win_size, step_size):
        w = df.iloc[start : start + win_size]
        ax, ay, az = w["acc_x"].values, w["acc_y"].values, w["acc_z"].values
        mag = np.sqrt(ax**2 + ay**2 + az**2)
        fft_vals = np.abs(rfft(mag - np.mean(mag)))
        ax_max, ax_min, ay_abs_max = np.max(ax), np.min(ax), np.max(np.abs(ay))
        sp_exc = w["speed_excess"].mean()

        records.append({
            "timestamp": round(w["timestamp"].iloc[0], 1),
            "lat": w["lat"].mean(), "lon": w["lon"].mean(),
            "event": classify_event(ax_max, ax_min, ay_abs_max, sp_exc),
            "ax_mean": np.mean(ax), "ax_std": np.std(ax), "ax_max": ax_max, "ax_min": ax_min,
            "ay_mean": np.mean(ay), "ay_std": np.std(ay), "ay_abs_max": ay_abs_max,
            "mag_std": np.std(mag), "mag_peak": np.max(mag),
            "jerk_x_max": np.max(np.abs(np.diff(ax) * FS)), "jerk_y_max": np.max(np.abs(np.diff(ay) * FS)),
            "yaw_rate_max": np.max(np.abs(w["yaw_rate"])), "spec_energy": np.sum(fft_vals**2) / len(fft_vals),
            "speed_kmh": w["speed_kmh"].mean(), "speed_excess": sp_exc,
            "speed_std_15s": w["speed_std_15s"].mean(), "curvature": w["curvature"].mean(),
            "is_motorway": 0, "prev_volatility": w["prev_volatility"].iloc[0],
            "long_volatility": w["long_volatility"].iloc[0], "spike_ratio": w["spike_ratio"].mean(),
        })

    wdf = pd.DataFrame(records)
    probs = MODEL.predict_proba(wdf[FEATURES])
    wdf["state"] = MODEL.predict(wdf[FEATURES])
    idx_agg, idx_emg = CLASSES.index("Aggressive_Driving"), CLASSES.index("Emergency_Manoeuvre")
    ctx_mult = 1.0 + 0.35 * np.tanh(wdf["speed_excess"] / 15.0) + 0.45 * np.tanh(wdf["curvature"] * 25.0)
    raw_risk = np.clip((100.0 * probs[:, idx_agg] + 40.0 * probs[:, idx_emg]) * ctx_mult, 0.0, 100.0)
    wdf["risk"] = pd.Series(raw_risk).ewm(alpha=0.25).mean()
    wdf["score"] = 100.0 - wdf["risk"]

    half = max(1, len(wdf) // 2)
    trip_score = float(wdf["score"].mean())
    early_score = float(wdf["score"].iloc[:half].mean())
    ev_counts = wdf["event"].value_counts().to_dict()

    points = [{
        "t": r["timestamp"], "lat": r["lat"], "lon": r["lon"],
        "risk": round(r["risk"], 1), "score": round(r["score"], 1),
        "state": r["state"], "event": r["event"],
        "spd": round(r["speed_kmh"], 1),
        "brk": round(abs(min(0.0, r["ax_min"])), 2),
        "lat_g": round(r["ay_abs_max"], 2)
    } for _, r in wdf.iterrows()]

    return {
        "duration_s": round(t_end - t_start, 1),
        "trip_score": trip_score,
        "early_score": early_score,
        "delta": trip_score - early_score,
        "max_speed": round(float(wdf["speed_kmh"].max()), 1),
        "event_counts": ev_counts,
        "aggr_count": int((wdf["state"] == "Aggressive_Driving").sum()),
        "emg_count": int((wdf["state"] == "Emergency_Manoeuvre").sum()),
        "center_lat": float(wdf["lat"].mean()),
        "center_lon": float(wdf["lon"].mean()),
        "points": points
    }

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "SmartDrive Context Monitor",
        "short_name": "SmartDrive",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b1120",
        "theme_color": "#0284c7",
        "icons": [
            {
                "src": "https://cdn-icons-png.flaticon.com/512/3202/3202926.png",
                "sizes": "512x512",
                "type": "image/png"
            }
        ]
    })

@app.route("/api/reset_live", methods=["POST"])
def reset_live():
    LIVE_STATE["ewma_risk"] = 8.0
    LIVE_STATE["score_history"] = [92.0]
    LIVE_STATE["vol_history"] = []
    LIVE_STATE["sim_step"] = 0
    LIVE_STATE["event_counts"] = {"Harsh_Braking": 0, "Sudden_Accel": 0, "Aggressive_Cornering": 0, "Speeding": 0}
    return jsonify({"ok": True})

@app.route("/api/live_predict", methods=["POST"])
def live_predict():
    data = request.json
    mode = data.get("mode", "sim")

    if mode == "sim":
        s = LIVE_STATE["sim_step"] % 24
        LIVE_STATE["sim_step"] += 1
        t = np.linspace(0, 3, 60)
        if s < 6:
            speed_kmh = 48.0 + np.random.uniform(-2, 2)
            ax = np.random.normal(0.01, 0.02, 60)
            ay = np.random.normal(0.0, 0.02, 60)
            yaw_max = 0.03
        elif s < 9:
            speed_kmh = 64.0 + np.random.uniform(0, 5)
            ax = np.random.normal(0.24, 0.04, 60)
            ay = np.random.normal(0.02, 0.03, 60)
            yaw_max = 0.06
        elif s < 12:
            speed_kmh = 42.0
            ax = np.random.normal(-0.02, 0.02, 60)
            ax[25:35] = -0.38
            ay = np.random.normal(0.0, 0.03, 60)
            yaw_max = 0.08
        elif s < 18:
            speed_kmh = 74.0 + np.random.uniform(-3, 4)
            ax = 0.18 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.05, 60)
            ay = 0.34 * np.cos(2 * np.pi * 1.0 * t) + np.random.normal(0, 0.05, 60)
            yaw_max = 0.45
        else:
            speed_kmh = 45.0
            ax = np.random.normal(0.0, 0.02, 60)
            ay = np.random.normal(0.0, 0.02, 60)
            yaw_max = 0.03
        az = np.random.normal(0.0, 0.02, 60)
    else:
        raw_acc = data.get("acc", [])
        raw_gyro = data.get("gyro", [])
        gps = data.get("gps", {})
        speed_kmh = float(gps.get("speed_kmh", 0.0))
        if len(raw_acc) < 2:
            ax = np.zeros(60)
            ay = np.zeros(60)
            az = np.zeros(60)
            yaw_max = 0.0
        else:
            acc_arr = np.array(raw_acc, dtype=float) / 9.81
            ax, ay, az = acc_arr[:, 0], acc_arr[:, 1], acc_arr[:, 2]
            yaw_max = float(np.max(np.abs(raw_gyro))) if len(raw_gyro) else 0.05

    mag = np.sqrt(ax**2 + ay**2 + az**2)
    fft_vals = np.abs(rfft(mag - np.mean(mag)))

    vol = float(np.std(ax) + np.std(ay))
    LIVE_STATE["vol_history"].append(vol)
    prev_vol = float(np.mean(LIVE_STATE["vol_history"][-8:]))
    long_vol = float(np.mean(LIVE_STATE["vol_history"][-30:]))
    spike_ratio = vol / (long_vol + 1e-3)

    speed_excess = max(0.0, speed_kmh - 50.0)
    curvature = min(0.5, yaw_max / max(speed_kmh / 3.6, 1.0))

    ax_max, ax_min, ay_abs_max = float(np.max(ax)), float(np.min(ax)), float(np.max(np.abs(ay)))
    event_name = classify_event(ax_max, ax_min, ay_abs_max, speed_excess)
    if event_name in LIVE_STATE["event_counts"]:
        LIVE_STATE["event_counts"][event_name] += 1

    row = pd.DataFrame([{
        "ax_mean": np.mean(ax), "ax_std": np.std(ax), "ax_max": ax_max, "ax_min": ax_min,
        "ay_mean": np.mean(ay), "ay_std": np.std(ay), "ay_abs_max": ay_abs_max,
        "mag_std": np.std(mag), "mag_peak": np.max(mag),
        "jerk_x_max": np.max(np.abs(np.diff(ax) * FS)) if len(ax) > 1 else 0.0,
        "jerk_y_max": np.max(np.abs(np.diff(ay) * FS)) if len(ay) > 1 else 0.0,
        "yaw_rate_max": yaw_max,
        "spec_energy": np.sum(fft_vals**2) / max(len(fft_vals), 1),
        "speed_kmh": speed_kmh, "speed_excess": speed_excess, "speed_std_15s": 0.0,
        "curvature": curvature, "is_motorway": 0,
        "prev_volatility": prev_vol, "long_volatility": long_vol, "spike_ratio": spike_ratio
    }])

    probs = MODEL.predict_proba(row[FEATURES])[0]
    state = str(MODEL.predict(row[FEATURES])[0])

    idx_agg = CLASSES.index("Aggressive_Driving")
    idx_emg = CLASSES.index("Emergency_Manoeuvre")
    ctx_mult = 1.0 + 0.35 * np.tanh(speed_excess / 15.0) + 0.45 * np.tanh(curvature * 25.0)
    raw_risk = float(np.clip((100.0 * probs[idx_agg] + 40.0 * probs[idx_emg]) * ctx_mult, 0.0, 100.0))

    LIVE_STATE["ewma_risk"] = 0.25 * raw_risk + 0.75 * LIVE_STATE["ewma_risk"]
    curr_score = 100.0 - LIVE_STATE["ewma_risk"]
    prev_score = float(np.mean(LIVE_STATE["score_history"][-10:]))
    LIVE_STATE["score_history"].append(curr_score)

    verdict = "YES (Genuinely Dangerous)" if state == "Aggressive_Driving" else (
              "NO (Normal Emergency Reaction)" if state == "Emergency_Manoeuvre" else "NO (Safe Driving)")

    return jsonify({
        "current_score": curr_score,
        "previous_score": prev_score,
        "delta": curr_score - prev_score,
        "dynamic_risk": LIVE_STATE["ewma_risk"],
        "speed_kmh": speed_kmh,
        "forward_accel_g": max(0.0, ax_max),
        "braking_g": abs(min(0.0, ax_min)),
        "cornering_g": ay_abs_max,
        "event": event_name,
        "counts": LIVE_STATE["event_counts"],
        "state": state,
        "verdict": verdict
    })

@app.route("/api/analyze_server_demo")
def analyze_server_demo():
    acc_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Linear Acceleration.csv"), recursive=True)
    gyro_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Gyroscope.csv"), recursive=True)
    loc_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Location.csv"), recursive=True)
    if not (acc_matches and gyro_matches and loc_matches):
        return jsonify({"error": f"No sample folder found on server. Upload your Phyphox .zip file below."})
    acc = pd.read_csv(max(acc_matches, key=os.path.getmtime))
    gyro = pd.read_csv(max(gyro_matches, key=os.path.getmtime))
    loc = pd.read_csv(max(loc_matches, key=os.path.getmtime))
    return jsonify(process_phyphox_dataframes(acc, gyro, loc))

@app.route("/api/analyze_zip", methods=["POST"])
def analyze_zip():
    f = request.files["file"]
    with zipfile.ZipFile(io.BytesIO(f.read())) as z:
        names = z.namelist()
        acc = pd.read_csv(z.open([n for n in names if n.endswith("Linear Acceleration.csv")][0]))
        gyro = pd.read_csv(z.open([n for n in names if n.endswith("Gyroscope.csv")][0]))
        loc = pd.read_csv(z.open([n for n in names if n.endswith("Location.csv")][0]))
    return jsonify(process_phyphox_dataframes(acc, gyro, loc))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
