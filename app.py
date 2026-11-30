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
  <title>SmartDrive Multimodal Telemetry & Iris AI</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #0b1120; color: #f8fafc; padding: 12px; }
    .header { text-align: center; margin-bottom: 10px; }
    .header h2 { margin: 0; font-size: 1.15rem; color: #38bdf8; }
    .header p { margin: 2px 0 0; font-size: 0.76rem; color: #94a3b8; }
    .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .tab-btn { flex: 1; padding: 10px; border: none; border-radius: 10px; background: #1e293b; color: #cbd5e1; font-weight: 700; font-size: 0.85rem; cursor: pointer; }
    .tab-btn.active { background: #0284c7; color: white; }
    .card { background: #1e293b; border-radius: 14px; padding: 14px; margin-bottom: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.35); }
    .sec-title { font-size: 0.74rem; font-weight: 700; text-transform: uppercase; color: #38bdf8; letter-spacing: 0.05em; margin: 0 0 8px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .top-score-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .score-ring { width: 112px; height: 112px; flex-shrink: 0; border-radius: 50%; display: flex; flex-direction: column; align-items: center; justify-content: center; border: 8px solid #22c55e; transition: border-color 0.3s; }
    .score-val { font-size: 2.05rem; font-weight: 800; line-height: 1; }
    .score-lbl { font-size: 0.64rem; color: #94a3b8; margin-top: 3px; text-transform: uppercase; }
    .score-meta { flex: 1; }
    .badge { display: inline-block; padding: 5px 10px; border-radius: 16px; font-weight: 700; font-size: 0.76rem; }
    .safe { background: rgba(34,197,94,0.2); color: #4ade80; }
    .emg  { background: rgba(245,158,11,0.2); color: #fbbf24; }
    .agg  { background: rgba(239,68,68,0.2); color: #f87171; }
    .spec { background: rgba(56,189,248,0.2); color: #38bdf8; }
    .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
    .stat-box { background: #0f172a; padding: 8px 6px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
    .stat-num { font-size: 1.0rem; font-weight: 800; color: #f8fafc; }
    .stat-name { font-size: 0.63rem; color: #94a3b8; margin-top: 2px; }
    .ev-box { background: #0f172a; padding: 8px 4px; border-radius: 10px; text-align: center; border-bottom: 3px solid #38bdf8; }
    .ev-num { font-size: 1.12rem; font-weight: 800; color: #fbbf24; }
    .ev-lbl { font-size: 0.61rem; color: #cbd5e1; margin-top: 2px; }
    .btn-row { display: flex; gap: 8px; margin-top: 8px; }
    .btn-primary { flex: 1; padding: 11px; border: none; border-radius: 10px; background: #22c55e; color: #052e16; font-size: 0.86rem; font-weight: 800; cursor: pointer; }
    .btn-sim { flex: 1; padding: 11px; border: none; border-radius: 10px; background: #38bdf8; color: #082f49; font-size: 0.86rem; font-weight: 800; cursor: pointer; }
    .btn-cam { width: 100%; padding: 11px; border: none; border-radius: 10px; background: #a855f7; color: #ffffff; font-size: 0.86rem; font-weight: 800; cursor: pointer; margin-top: 8px; }
    .btn-stop { background: #ef4444 !important; color: white !important; }
    .cam-wrap { position: relative; width: 100%; max-width: 320px; margin: 8px auto; border-radius: 12px; overflow: hidden; border: 2px solid #38bdf8; background: #000; }
    .cam-wrap video, .cam-wrap canvas { display: block; width: 100%; height: auto; transform: scaleX(-1); }
    .cam-wrap canvas { position: absolute; top: 0; left: 0; pointer-events: none; }
    .log-list { max-height: 165px; overflow-y: auto; font-size: 0.74rem; background: #0f172a; border-radius: 10px; padding: 8px; }
    .log-item { padding: 5px 6px; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; gap: 6px; }
    #map { height: 230px; border-radius: 12px; margin-top: 10px; }
    .hidden { display: none; }
    input[type="file"] { width: 100%; padding: 8px; background: #0f172a; border-radius: 8px; color: #cbd5e1; margin-bottom: 8px; font-size: 0.8rem; }
  </style>
</head>
<body>
  <div class="header">
    <h2>SmartDrive Multimodal Telemetry & Iris AI</h2>
    <p>IMU + GPS Context Classifier & Eyewear-Adaptive Iris Monitor</p>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('live')">Live Monitor</button>
    <button class="tab-btn" onclick="switchTab('post')">Post-Trip Analysis</button>
  </div>

  <!-- TAB 1: LIVE TELEMETRY, IRIS TRACKING & SCORE -->
  <div id="tab-live">
    <div class="card">
      <div class="top-score-row">
        <div class="score-ring" id="scoreRing">
          <div class="score-val" id="currScore">92</div>
          <div class="score-lbl">Driver Score</div>
        </div>
        <div class="score-meta">
          <div id="stateBadge" class="badge safe">Safe & Awake</div>
          <div style="font-size:0.77rem; color:#e2e8f0; margin-top:6px;" id="eventBadge">Event: Normal Cruising</div>
          <div style="font-size:0.73rem; color:#94a3b8; margin-top:4px;" id="dangerText">Danger: NO (Safe)</div>
          <div style="font-size:0.73rem; color:#38bdf8; margin-top:4px;">Prev Score: <b id="prevScore">92.0</b> (<span id="scoreDelta">+0.0</span>)</div>
        </div>
      </div>
    </div>

    <!-- FRONT-CAMERA IRIS, SPECS & DROWSINESS MODULE -->
    <div class="card">
      <div class="sec-title">
        <span>Front-Camera Iris & Specs AI</span>
        <span id="eyeBadge" class="badge safe" style="font-size:0.66rem; padding:2px 8px;">CAMERA OFF</span>
      </div>
      <div id="camContainer" class="cam-wrap hidden">
        <video id="driverVideo" autoplay playsinline muted></video>
        <canvas id="irisCanvas"></canvas>
      </div>
      <div class="grid-4">
        <div class="stat-box">
          <div class="stat-num" id="specsVal">--</div>
          <div class="stat-name">Eyewear</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="earVal">--</div>
          <div class="stat-name">Eye Open</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="perclosVal">0%</div>
          <div class="stat-name">PERCLOS</div>
        </div>
        <div class="stat-box">
          <div class="stat-num" id="irisVelVal">--</div>
          <div class="stat-name">Iris Vel</div>
        </div>
      </div>
      <button class="btn-cam" id="camBtn" onclick="toggleCamera()">Camera Only (Test Iris & Specs)</button>
      <p id="camStatus" style="font-size:0.71rem; color:#94a3b8; text-align:center; margin:6px 0 0;">Auto-detects eyeglasses/specs & calibrates eye baseline in 3 seconds.</p>
    </div>

    <div class="card">
      <div class="sec-title">Live Vehicle Kinematics</div>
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
          <div class="stat-name">Fused Risk</div>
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
        <button class="btn-primary" id="sensorBtn" onclick="toggleMode('sensor')">Phone Sensors + Cam</button>
        <button class="btn-sim" id="simBtn" onclick="toggleMode('sim')">Live Demo Drive</button>
      </div>
      <p id="sensorStatus" style="font-size:0.71rem; color:#94a3b8; text-align:center; margin:6px 0 0;">Tap <b>Phone Sensors + Cam</b> to run all sensors & iris AI together.</p>
    </div>

    <div class="card">
      <div class="sec-title">Live Event, Iris & Danger Log</div>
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

// --- MEDIAPIPE IRIS, SPECS & DROWSINESS STATE ---
let faceLandmarker = null;
let camActive = false;
let camStream = null;
let closedHistory = [];
let continuousClosedStart = null;
let prevIrisPos = null;
let prevIrisTime = 0;
let lastSpokenAlert = 0;
let lastVideoTime = -1;

// Adaptive baseline for eyeglasses/specs wearers
let calibEARs = [];
let baselineEAR = 0.29;
let specsScores = [];
let hasSpecs = false;

// Offscreen canvas for pixel-level nose-bridge & lens-frame edge detection
const probeCanvas = document.createElement('canvas');
const probeCtx = probeCanvas.getContext('2d', { willReadFrequently: true });

let eyeTelemetry = {
  camera_active: false,
  eye_state: "OFF",
  has_specs: false,
  ear: 0.30,
  perclos: 0.0,
  iris_velocity: 0.0,
  closed_duration: 0.0
};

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

function speakAlert(text) {
  const now = Date.now();
  if (now - lastSpokenAlert < 5500) return;
  lastSpokenAlert = now;
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    const msg = new SpeechSynthesisUtterance(text);
    msg.rate = 1.05;
    window.speechSynthesis.speak(msg);
  }
}

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function computeEAR(lm, idx) {
  const v1 = dist2D(lm[idx[1]], lm[idx[5]]);
  const v2 = dist2D(lm[idx[2]], lm[idx[4]]);
  const h = dist2D(lm[idx[0]], lm[idx[3]]) + 1e-6;
  return (v1 + v2) / (2.0 * h);
}

// Detect eyeglasses/specs via nose-bridge frame contrast + lens reflection variance
function detectEyeglasses(video, lm) {
  try {
    const w = 160;
    const h = Math.max(90, Math.round((video.videoHeight / video.videoWidth) * w));
    probeCanvas.width = w;
    probeCanvas.height = h;
    probeCtx.drawImage(video, 0, 0, w, h);

    // Nose bridge landmark 168 & between eyes (6, 197)
    const nb = lm[168];
    const cx = Math.floor(nb.x * w);
    const cy = Math.floor(nb.y * h);
    const rx = Math.max(4, Math.floor(dist2D(lm[133], lm[362]) * w * 0.45));
    const ry = Math.max(4, Math.floor(rx * 0.7));

    const x0 = Math.max(1, cx - rx);
    const y0 = Math.max(1, cy - ry);
    const bw = Math.min(w - x0 - 1, rx * 2);
    const bh = Math.min(h - y0 - 1, ry * 2);
    if (bw < 4 || bh < 4) return false;

    const img = probeCtx.getImageData(x0, y0, bw, bh).data;
    let edgeSum = 0;
    let count = 0;
    for (let y = 1; y < bh - 1; y++) {
      for (let x = 1; x < bw - 1; x++) {
        const idx = (y * bw + x) * 4;
        const idxUp = ((y - 1) * bw + x) * 4;
        const idxDn = ((y + 1) * bw + x) * 4;
        const lumUp = 0.299*img[idxUp] + 0.587*img[idxUp+1] + 0.114*img[idxUp+2];
        const lumDn = 0.299*img[idxDn] + 0.587*img[idxDn+1] + 0.114*img[idxDn+2];
        // Horizontal frame edge across the nose bridge produces strong vertical luminance gradient
        edgeSum += Math.abs(lumDn - lumUp);
        count++;
      }
    }
    const meanGrad = edgeSum / Math.max(count, 1);
    specsScores.push(meanGrad > 14.5 ? 1 : 0);
    if (specsScores.length > 25) specsScores.shift();
    const vote = specsScores.reduce((a, b) => a + b, 0) / specsScores.length;
    return vote >= 0.45;
  } catch (e) {
    return hasSpecs;
  }
}

async function initFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  document.getElementById('camStatus').textContent = "Loading 478-Point Iris & Blendshape AI...";
  const mp = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const vision = await mp.FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  const modelUrl = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
  const opts = {
    baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
    outputFaceBlendshapes: true,
    runningMode: "VIDEO",
    numFaces: 1
  };
  try {
    faceLandmarker = await mp.FaceLandmarker.createFromOptions(vision, opts);
  } catch (gpuErr) {
    opts.baseOptions.delegate = "CPU";
    faceLandmarker = await mp.FaceLandmarker.createFromOptions(vision, opts);
  }
  return faceLandmarker;
}

async function startCameraOnly() {
  if (camActive) return;
  const btn = document.getElementById('camBtn');
  const wrap = document.getElementById('camContainer');
  const video = document.getElementById('driverVideo');

  try {
    await initFaceLandmarker();
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 480 }, height: { ideal: 360 } },
      audio: false
    });
    video.srcObject = camStream;
    await new Promise(resolve => {
      video.onloadedmetadata = () => resolve();
    });
    await video.play();

    camActive = true;
    lastVideoTime = -1;
    eyeTelemetry.camera_active = true;
    closedHistory = [];
    continuousClosedStart = null;
    prevIrisPos = null;
    calibEARs = [];
    baselineEAR = 0.29;
    specsScores = [];

    wrap.classList.remove('hidden');
    btn.textContent = "Stop Driver Iris Camera";
    btn.classList.add("btn-stop");
    document.getElementById('eyeBadge').textContent = "CALIBRATING 3s...";
    document.getElementById('camStatus').textContent = "Keep eyes open 3s to calibrate eyewear/specs baseline...";

    requestAnimationFrame(processIrisFrame);
  } catch (err) {
    document.getElementById('camStatus').textContent = "Camera Error: " + err.message;
  }
}

function stopCameraOnly() {
  if (!camActive) return;
  const btn = document.getElementById('camBtn');
  const wrap = document.getElementById('camContainer');
  camActive = false;
  eyeTelemetry.camera_active = false;
  eyeTelemetry.eye_state = "OFF";
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  wrap.classList.add('hidden');
  btn.textContent = "Camera Only (Test Iris & Specs)";
  btn.classList.remove("btn-stop");
  document.getElementById('eyeBadge').textContent = "CAMERA OFF";
  document.getElementById('eyeBadge').className = "badge safe";
  document.getElementById('specsVal').textContent = "--";
  document.getElementById('earVal').textContent = "--";
  document.getElementById('perclosVal').textContent = "0%";
  document.getElementById('irisVelVal').textContent = "--";
  document.getElementById('camStatus').textContent = "Front camera stopped.";
}

async function toggleCamera() {
  if (camActive) {
    stopCameraOnly();
    if (!activeMode && intervalId) {
      clearInterval(intervalId); clearInterval(timerId);
      intervalId = null; timerId = null;
    }
  } else {
    await startCameraOnly();
    if (!activeMode && !intervalId) {
      startTime = Date.now();
      await fetch('/api/reset_live', { method: 'POST' });
      timerId = setInterval(() => {
        document.getElementById('elapsedTime').textContent = formatTime((Date.now() - startTime) / 1000);
      }, 500);
      intervalId = setInterval(sendWindow, 1500);
    }
  }
}

function processIrisFrame() {
  if (!camActive) return;
  const video = document.getElementById('driverVideo');
  const canvas = document.getElementById('irisCanvas');
  const ctx = canvas.getContext('2d');

  try {
    if (video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const nowMs = performance.now();
      const res = faceLandmarker.detectForVideo(video, nowMs);

      if (res && res.faceLandmarks && res.faceLandmarks.length > 0) {
        const lm = res.faceLandmarks[0];
        const leftEAR = computeEAR(lm, [33, 160, 158, 133, 153, 144]);
        const rightEAR = computeEAR(lm, [362, 385, 387, 263, 373, 380]);
        const ear = (leftEAR + rightEAR) / 2.0;

        // Detect specs/eyeglasses
        hasSpecs = detectEyeglasses(video, lm);
        document.getElementById('specsVal').textContent = hasSpecs ? "SPECS ON" : "NO SPECS";
        document.getElementById('specsVal').style.color = hasSpecs ? "#38bdf8" : "#cbd5e1";

        // Extract neural blink probability from MediaPipe Blendshapes (robust with glasses!)
        let neuralBlink = 0.0;
        if (res.faceBlendshapes && res.faceBlendshapes.length > 0) {
          const cats = res.faceBlendshapes[0].categories;
          let bL = 0, bR = 0;
          for (let c of cats) {
            if (c.categoryName === "eyeBlinkLeft") bL = c.score;
            if (c.categoryName === "eyeBlinkRight") bR = c.score;
          }
          neuralBlink = (bL + bR) * 0.5;
        }

        // 3-second adaptive baseline calibration (first 45 open-eye frames)
        if (calibEARs.length < 45 && neuralBlink < 0.45 && ear > 0.16) {
          calibEARs.push(ear);
          baselineEAR = calibEARs.reduce((a, b) => a + b, 0) / calibEARs.length;
        }

        // Adaptive threshold: specs wearers get a slightly lower EAR cutoff + neural blendshape confirmation
        const earThresh = Math.max(0.155, baselineEAR * (hasSpecs ? 0.68 : 0.72));
        const isClosed = (neuralBlink > 0.58) || (ear < earThresh && neuralBlink > 0.35);

        // Iris center landmarks (468 & 473)
        const lIris = (lm.length > 473) ? lm[468] : { x: (lm[159].x + lm[145].x)*0.5, y: (lm[159].y + lm[145].y)*0.5 };
        const rIris = (lm.length > 473) ? lm[473] : { x: (lm[386].x + lm[374].x)*0.5, y: (lm[386].y + lm[374].y)*0.5 };

        const eyeSpan = dist2D(lm[33], lm[263]) + 1e-6;
        const irisMid = {
          x: ((lIris.x + rIris.x) * 0.5 - lm[1].x) / eyeSpan,
          y: ((lIris.y + rIris.y) * 0.5 - lm[1].y) / eyeSpan
        };

        let irisVel = 0.0;
        if (prevIrisPos && prevIrisTime > 0) {
          const dt = Math.max((nowMs - prevIrisTime) / 1000.0, 0.016);
          irisVel = dist2D(irisMid, prevIrisPos) / dt;
        }
        prevIrisPos = irisMid;
        prevIrisTime = nowMs;

        // 30s PERCLOS window
        const nowSec = Date.now() / 1000.0;
        closedHistory.push({ t: nowSec, closed: isClosed ? 1 : 0 });
        closedHistory = closedHistory.filter(item => nowSec - item.t <= 30.0);
        const perclos = closedHistory.reduce((acc, x) => acc + x.closed, 0) / Math.max(closedHistory.length, 1);

        if (isClosed) {
          if (!continuousClosedStart) continuousClosedStart = nowSec;
        } else {
          continuousClosedStart = null;
        }
        const closedDur = continuousClosedStart ? (nowSec - continuousClosedStart) : 0.0;

        let eyeState = "AWAKE";
        if (closedDur >= 1.5 || perclos >= 0.35) {
          eyeState = "SLEEPING";
          speakAlert("Wake up! Driver sleeping detected!");
        } else if (perclos >= 0.16 || (irisVel < 0.03 && ear < baselineEAR * 0.80)) {
          eyeState = "DROWSY";
          speakAlert("Drowsiness warning. Please stay alert.");
        }

        eyeTelemetry = {
          camera_active: true,
          eye_state: eyeState,
          has_specs: hasSpecs,
          ear: ear,
          perclos: perclos,
          iris_velocity: irisVel,
          closed_duration: closedDur
        };

        document.getElementById('earVal').textContent = ear.toFixed(2);
        document.getElementById('perclosVal').textContent = Math.round(perclos * 100) + "%";
        document.getElementById('irisVelVal').textContent = irisVel.toFixed(2);
        const modeTxt = hasSpecs ? "Specs Mode Calibrated" : "Standard Eye Mode";
        document.getElementById('camStatus').textContent = `${modeTxt} • Base EAR: ${baselineEAR.toFixed(2)} • Closed: ${closedDur.toFixed(1)}s`;

        const eBadge = document.getElementById('eyeBadge');
        eBadge.textContent = eyeState === "AWAKE" ? (hasSpecs ? "AWAKE • SPECS OK" : "AWAKE • ACTIVE") :
                             (eyeState === "DROWSY" ? "DROWSY • SLOW DRIFT" : "SLEEPING ALERT!");
        eBadge.className = "badge " + (eyeState === "AWAKE" ? "safe" : (eyeState === "DROWSY" ? "emg" : "agg"));

        // Draw live iris crosshairs & optional glasses frame indicator
        const strokeCol = eyeState === "AWAKE" ? "#4ade80" : (eyeState === "DROWSY" ? "#fbbf24" : "#ef4444");
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 2.2;

        [lIris, rIris].forEach(pt => {
          const cx = pt.x * canvas.width;
          const cy = pt.y * canvas.height;
          ctx.beginPath();
          ctx.arc(cx, cy, 9, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx - 14, cy); ctx.lineTo(cx + 14, cy);
          ctx.moveTo(cx, cy - 14); ctx.lineTo(cx, cy + 14);
          ctx.stroke();
        });

        if (hasSpecs) {
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.5;
          const bx1 = lm[133].x * canvas.width;
          const by1 = lm[133].y * canvas.height;
          const bx2 = lm[362].x * canvas.width;
          const by2 = lm[362].y * canvas.height;
          ctx.beginPath();
          ctx.moveTo(bx1, by1);
          ctx.lineTo(bx2, by2);
          ctx.stroke();
        }
      } else {
        document.getElementById('camStatus').textContent = "Face not detected — center face in front camera";
      }
    }
  } catch (frameErr) {
    console.warn("Iris frame skip:", frameErr);
  }
  requestAnimationFrame(processIrisFrame);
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
    const wasSensor = (activeMode === 'sensor');
    activeMode = null;
    sensorBtn.textContent = "Phone Sensors + Cam"; sensorBtn.classList.remove("btn-stop");
    simBtn.textContent = "Live Demo Drive"; simBtn.classList.remove("btn-stop");
    document.getElementById('sensorStatus').textContent = "Monitoring stopped.";
    window.removeEventListener('devicemotion', handleMotion);
    if (watchId) navigator.geolocation.clearWatch(watchId);
    if (wasSensor) stopCameraOnly();
    if (!camActive) {
      clearInterval(intervalId); clearInterval(timerId);
      intervalId = null; timerId = null;
    }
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
    sensorBtn.textContent = "Stop All Sensors & Cam"; sensorBtn.classList.add("btn-stop");
    document.getElementById('sensorStatus').textContent = "Starting IMU, GPS & Front Iris Camera...";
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

    await startCameraOnly();
  } else {
    simBtn.textContent = "Stop Demo"; simBtn.classList.add("btn-stop");
    document.getElementById('sensorStatus').textContent = "Running Live Simulated Drive...";
  }

  if (!timerId) {
    timerId = setInterval(() => {
      document.getElementById('elapsedTime').textContent = formatTime((Date.now() - startTime) / 1000);
    }, 500);
  }
  if (!intervalId) {
    intervalId = setInterval(sendWindow, 1500);
  }
}

async function sendWindow() {
  const elapsed = (Date.now() - startTime) / 1000;
  const sampleCount = accBuf.length;
  const effectiveMode = activeMode || "camera_only";
  let payload = {
    mode: effectiveMode,
    acc: accBuf,
    gyro: gyroBuf,
    gps: gpsData,
    elapsed: elapsed,
    eye: eyeTelemetry
  };
  accBuf = []; gyroBuf = [];

  const res = await fetch('/api/live_predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  });
  const d = await res.json();

  if (activeMode === 'sensor') {
    const camTxt = camActive ? (d.has_specs ? " + Iris(Specs)" : " + Iris Cam") : "";
    if (sampleCount > 0) {
      document.getElementById('sensorStatus').textContent = `All Active • ${sampleCount} IMU/win • GPS${camTxt}`;
    } else {
      document.getElementById('sensorStatus').textContent = `0 IMU samples (check motion permission)${camTxt}`;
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

  const eyeTag = d.eye_state !== "OFF" ? ` | Eye: ${d.eye_state}${d.has_specs ? " (Specs)" : ""}` : "";
  document.getElementById('eventBadge').textContent = "Event: " + d.event.replace("_", " ") + eyeTag;
  document.getElementById('dangerText').textContent = "Danger: " + d.verdict;

  const ring = document.getElementById('scoreRing');
  const badge = document.getElementById('stateBadge');
  badge.textContent = d.combined_label;
  badge.className = "badge " + (d.current_score >= 75 ? "safe" : (d.current_score >= 45 ? "emg" : "agg"));
  ring.style.borderColor = d.current_score >= 75 ? "#22c55e" : (d.current_score >= 45 ? "#f59e0b" : "#ef4444");

  const logBox = document.getElementById('liveLog');
  const col = d.current_score >= 75 ? "#4ade80" : (d.current_score >= 45 ? "#fbbf24" : "#f87171");
  const eyeLogStr = d.eye_state !== "OFF" ? ` • Eye:${d.eye_state}${d.has_specs ? "[Specs]" : ""}` : "";
  logBox.innerHTML = `<div class="log-item"><span><b>${formatTime(elapsed)}</b> • ${d.event.replace("_"," ")}${eyeLogStr}</span><span style="color:${col};font-weight:700;">Score ${Math.round(d.current_score)}</span></div>` + logBox.innerHTML;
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
    const col = p.risk < 25 ? '#22c55e' : (p.risk < 55 ? '#fbbf24' : '#f87171');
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
        "name": "SmartDrive Multimodal Monitor",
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
    kin_risk = float(np.clip((100.0 * probs[idx_agg] + 40.0 * probs[idx_emg]) * ctx_mult, 0.0, 100.0))

    eye = data.get("eye", {})
    cam_active = bool(eye.get("camera_active", False))
    eye_state = str(eye.get("eye_state", "OFF"))
    has_specs = bool(eye.get("has_specs", False))
    perclos = float(eye.get("perclos", 0.0))
    iris_vel = float(eye.get("iris_velocity", 0.0))
    closed_dur = float(eye.get("closed_duration", 0.0))

    eye_risk = 0.0
    if cam_active:
        if eye_state == "SLEEPING" or closed_dur >= 1.5:
            eye_risk = 98.0
        elif eye_state == "DROWSY":
            eye_risk = float(np.clip(35.0 + 120.0 * perclos, 35.0, 75.0))
        else:
            eye_risk = float(np.clip(60.0 * perclos, 0.0, 18.0))

    combined_raw_risk = float(np.clip(
        max(kin_risk, eye_risk) + 0.25 * min(kin_risk, eye_risk),
        0.0, 100.0
    ))

    LIVE_STATE["ewma_risk"] = 0.25 * combined_raw_risk + 0.75 * LIVE_STATE["ewma_risk"]
    curr_score = 100.0 - LIVE_STATE["ewma_risk"]
    prev_score = float(np.mean(LIVE_STATE["score_history"][-10:]))
    LIVE_STATE["score_history"].append(curr_score)

    if eye_state == "SLEEPING":
        combined_label = "DRIVER SLEEPING ALERT"
        verdict = "YES (Microsleep / Eyes Closed)"
    elif eye_state == "DROWSY":
        combined_label = "Drowsy / Slow Iris Drift"
        verdict = "YES (Fatigue / Slow Gaze)"
    elif state == "Aggressive_Driving":
        combined_label = "Aggressive Driving"
        verdict = "YES (Genuinely Dangerous)"
    elif state == "Emergency_Manoeuvre":
        combined_label = "Emergency Manoeuvre"
        verdict = "NO (Normal Emergency Reaction)"
    else:
        combined_label = "Safe & Awake" if cam_active else "Safe Driving"
        verdict = "NO (Safe Driving)"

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
        "eye_state": eye_state,
        "has_specs": has_specs,
        "perclos": perclos,
        "iris_velocity": iris_vel,
        "combined_label": combined_label,
        "verdict": verdict
    })

@app.route("/api/analyze_server_demo")
def analyze_server_demo():
    acc_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Linear Acceleration.csv"), recursive=True)
    gyro_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Gyroscope.csv"), recursive=True)
    loc_matches = glob.glob(os.path.join(DEMO_DIR, "**", "Location.csv"), recursive=True)
    if not (acc_matches and gyro_matches and loc_matches):
        return jsonify({"error": "No sample folder found on server. Upload your Phyphox .zip file below."})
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
