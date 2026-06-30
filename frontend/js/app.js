"use strict";

const byId = (id) => document.getElementById(id);
const elements = {
  video: byId("cameraVideo"),
  cameraWrapper: byId("cameraWrapper"),
  overlay: byId("overlayCanvas"),
  capture: byId("captureCanvas"),
  placeholder: byId("cameraPlaceholder"),
  cameraBadge: byId("cameraBadge"),
  cameraMessage: byId("cameraMessage"),
  start: byId("startButton"),
  stop: byId("stopButton"),
  snapshot: byId("snapshotButton"),
  reset: byId("resetButton"),
  targetFps: byId("targetFps"),
  mirror: byId("mirrorToggle"),
  emotion: byId("emotionToggle"),
  age: byId("ageToggle"),
  landmarks: byId("landmarkToggle"),
  checkApi: byId("checkApiBtn"),
  apiDot: byId("apiDot"),
  apiStatus: byId("apiStatus"),
  modelSummary: byId("modelSummary"),
  modelChips: byId("modelChips"),
  faceCount: byId("faceCount"),
  frameCount: byId("frameCount"),
  latency: byId("latencyValue"),
  actualFps: byId("actualFps"),
  inference: byId("inferenceValue"),
  detector: byId("detectorValue"),
  state: byId("detectionState"),
  faceList: byId("faceList"),
  httpStatus: byId("httpStatus"),
  processStatus: byId("processStatus"),
  responseTime: byId("clientResponseTime"),
  detectionTime: byId("detectionTime"),
  json: byId("jsonOutput"),
  debug: byId("debugOutput"),
  copyJson: byId("copyJsonButton"),
  imageInput: byId("imageInput"),
  uploadPreview: byId("uploadPreview"),
  uploadWrapper: byId("uploadPreviewWrapper"),
  uploadOverlay: byId("uploadOverlay"),
  uploadPlaceholder: byId("uploadPlaceholder"),
  downloadPrediction: byId("downloadPredictionButton"),
  downloadPredictionJson: byId("downloadPredictionJsonButton"),
  uploadActionStatus: byId("uploadActionStatus"),
};

const overlayContext = elements.overlay.getContext("2d");
const captureContext = elements.capture.getContext("2d", { alpha: false });
const uploadContext = elements.uploadOverlay.getContext("2d");
let sessionId = globalThis.crypto?.randomUUID?.() || `session-${Date.now()}`;

let stream = null;
let cameraRunning = false;
let requestInProgress = false;
let loopTimer = null;
let latestData = null;
let processedFrames = 0;
let lastCompletedAt = null;
let smoothedFps = 0;
let lastJson = elements.json.textContent;
let activeRequestController = null;
let latestImagePrediction = null;
let latestUploadedImageName = "hasil-prediksi";
let latestUploadDataUrl = null;


function setDownloadButtonsEnabled(enabled) {
  [elements.downloadPrediction, elements.downloadPredictionJson].forEach((button) => {
    if (!button) return;
    button.disabled = !enabled;
    button.setAttribute("aria-disabled", String(!enabled));
  });
}

function setUploadActionStatus(text, type = "info") {
  if (!elements.uploadActionStatus) return;
  elements.uploadActionStatus.textContent = text;
  elements.uploadActionStatus.className = `upload-action-status ${type}`;
}

function sanitizeFileName(fileName) {
  const withoutExtension = String(fileName || "hasil-prediksi").replace(/\.[^/.]+$/, "");
  return withoutExtension
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-zA-Z0-9_-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "") || "hasil-prediksi";
}

function validateUploadFile(file) {
  const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
  if (!allowedTypes.has(file.type)) {
    throw new Error("Format gambar harus JPG, PNG, atau WebP.");
  }
  if (file.size > 8 * 1024 * 1024) {
    throw new Error("Ukuran gambar melebihi batas maksimal 8 MB.");
  }
}

function clearLatestUploadSource() {
  latestUploadDataUrl = null;
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve(String(reader.result || "")), { once: true });
    reader.addEventListener("error", () => reject(new Error("File gambar gagal dibaca.")), { once: true });
    reader.addEventListener("abort", () => reject(new Error("Pembacaan file gambar dibatalkan.")), { once: true });
    reader.readAsDataURL(file);
  });
}

function waitForImageReady(image) {
  return new Promise((resolve, reject) => {
    if (image.complete && image.naturalWidth > 0 && image.naturalHeight > 0) {
      resolve();
      return;
    }

    const handleLoad = () => {
      cleanup();
      if (image.naturalWidth > 0 && image.naturalHeight > 0) resolve();
      else reject(new Error("Dimensi gambar tidak valid."));
    };

    const handleError = () => {
      cleanup();
      reject(new Error("Gambar tidak dapat ditampilkan oleh browser."));
    };

    const cleanup = () => {
      image.removeEventListener("load", handleLoad);
      image.removeEventListener("error", handleError);
    };

    image.addEventListener("load", handleLoad, { once: true });
    image.addEventListener("error", handleError, { once: true });
  });
}

function resetUploadResult({ clearPreview = false } = {}) {
  latestImagePrediction = null;
  setDownloadButtonsEnabled(false);
  uploadContext.clearRect(0, 0, elements.uploadOverlay.width, elements.uploadOverlay.height);

  if (clearPreview) {
    clearLatestUploadSource();
    elements.imageInput.value = "";
    elements.uploadPreview.removeAttribute("src");
    elements.uploadPreview.hidden = true;
    elements.uploadPreview.classList.remove("is-visible");
    elements.uploadOverlay.hidden = true;
    elements.uploadPlaceholder.hidden = false;
    elements.uploadWrapper.classList.remove("has-image");
    elements.uploadWrapper.style.removeProperty("aspect-ratio");
    setUploadActionStatus("Pilih gambar untuk mengaktifkan tombol unduh.", "info");
  }
}

function triggerBlobDownload(blob, fileName) {
  const downloadUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = downloadUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
}

function setBadge(element, text, type = "neutral") {
  element.textContent = text;
  element.className = `badge ${type}`;
}

function setCameraMessage(text, type = "info") {
  elements.cameraMessage.textContent = text;
  elements.cameraMessage.className = `inline-message ${type}`;
}

function modelChip(label, loaded) {
  return `<span class="model-chip ${loaded ? "on" : "off"}">${label}: ${loaded ? "siap" : "belum ada"}</span>`;
}

async function checkApi() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    const data = await response.json();
    const models = data.models || {};
    elements.apiDot.className = `status-dot ${data.status === "online" ? "online" : "degraded"}`;
    elements.apiStatus.textContent = data.status === "online" ? "API aktif" : "API aktif dengan model terbatas";
    elements.modelSummary.textContent = models.face_detector?.name || "Detektor belum tersedia";
    elements.modelChips.innerHTML = [
      modelChip("Detektor", Boolean(models.face_detector?.loaded)),
      modelChip("Landmark", Boolean(models.face_detector?.landmarks)),
      modelChip("Emosi", Boolean(models.emotion?.loaded)),
      modelChip("Usia", Boolean(models.age?.loaded)),
    ].join("");
    if (data.setup_hint) setCameraMessage(`${data.setup_hint}. Deteksi wajah tetap memakai fallback jika tersedia.`, "info");
    return data;
  } catch (error) {
    elements.apiDot.className = "status-dot";
    elements.apiStatus.textContent = "API tidak terhubung";
    elements.modelSummary.textContent = "Jalankan python app.py";
    elements.modelChips.innerHTML = "";
    setCameraMessage(`API tidak dapat dihubungi: ${error.message}`, "error");
    return null;
  }
}

function syncCanvasSize() {
  const width = elements.video.videoWidth;
  const height = elements.video.videoHeight;
  if (!width || !height) return;
  elements.overlay.width = width;
  elements.overlay.height = height;
  elements.cameraWrapper.style.aspectRatio = `${width} / ${height}`;
  if (latestData) drawDetections(overlayContext, elements.overlay, latestData, elements.mirror.checked);
}

async function startCamera() {
  if (cameraRunning) return;
  await checkApi();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });
    elements.video.srcObject = stream;
    await elements.video.play();
    syncCanvasSize();
    elements.placeholder.classList.add("hidden");
    elements.video.classList.toggle("mirrored", elements.mirror.checked);
    cameraRunning = true;
    elements.start.disabled = true;
    elements.stop.disabled = false;
    elements.snapshot.disabled = false;
    setBadge(elements.cameraBadge, "Kamera aktif", "success");
    setCameraMessage("Kamera aktif. Arahkan wajah ke area video dengan pencahayaan dari depan.", "success");
    scheduleNextFrame(0);
  } catch (error) {
    setCameraMessage(`Kamera gagal diaktifkan: ${error.message}`, "error");
    setBadge(elements.cameraBadge, "Kamera gagal", "error");
  }
}

function stopCamera() {
  cameraRunning = false;
  requestInProgress = false;
  activeRequestController?.abort();
  activeRequestController = null;
  clearTimeout(loopTimer);
  loopTimer = null;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  elements.video.srcObject = null;
  elements.placeholder.classList.remove("hidden");
  overlayContext.clearRect(0, 0, elements.overlay.width, elements.overlay.height);
  elements.start.disabled = false;
  elements.stop.disabled = true;
  elements.snapshot.disabled = true;
  setBadge(elements.cameraBadge, "Kamera mati", "neutral");
  setCameraMessage("Kamera dihentikan. Frame tidak disimpan.", "info");
}

function scheduleNextFrame(delayOverride = null) {
  clearTimeout(loopTimer);
  if (!cameraRunning) return;
  const target = Math.max(1, Number(elements.targetFps.value || 5));
  const delay = delayOverride ?? Math.max(1000 / target, 60);
  loopTimer = setTimeout(detectionLoop, delay);
}

async function detectionLoop() {
  if (!cameraRunning) return;
  if (!requestInProgress && elements.video.readyState >= 2) {
    requestInProgress = true;
    try {
      await processCurrentFrame();
    } finally {
      requestInProgress = false;
    }
  }
  scheduleNextFrame();
}

function captureDimensions() {
  const sourceWidth = elements.video.videoWidth;
  const sourceHeight = elements.video.videoHeight;
  const maxWidth = 640;
  if (sourceWidth <= maxWidth) return { width: sourceWidth, height: sourceHeight };
  const scale = maxWidth / sourceWidth;
  return { width: Math.round(sourceWidth * scale), height: Math.round(sourceHeight * scale) };
}

function canvasToBlob(canvas, quality = 0.72) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Frame gagal dikonversi menjadi JPEG.")), "image/jpeg", quality);
  });
}

async function processCurrentFrame() {
  const dimensions = captureDimensions();
  if (!dimensions.width || !dimensions.height) return;
  elements.capture.width = dimensions.width;
  elements.capture.height = dimensions.height;
  captureContext.drawImage(elements.video, 0, 0, dimensions.width, dimensions.height);
  const blob = await canvasToBlob(elements.capture);
  const form = new FormData();
  form.append("file", blob, "webcam-frame.jpg");
  form.append("session_id", sessionId);
  form.append("analyze_emotion", String(elements.emotion.checked));
  form.append("analyze_age", String(elements.age.checked));
  form.append("tracking", "true");

  setBadge(elements.state, "Memproses", "warning");
  elements.processStatus.textContent = "Memproses";
  const requestStart = performance.now();
  try {
    activeRequestController = new AbortController();
    const response = await fetch("/api/detect", { method: "POST", body: form, signal: activeRequestController.signal });
    const data = await response.json();
    const completedAt = performance.now();
    const clientMs = completedAt - requestStart;
    elements.httpStatus.textContent = `${response.status} ${response.statusText}`;
    elements.responseTime.textContent = `${clientMs.toFixed(1)} ms`;
    elements.detectionTime.textContent = new Date().toLocaleString("id-ID");
    if (!response.ok) throw new Error(data.detail || data.message || "API mengembalikan error.");
    updateActualFps(completedAt);
    processedFrames += 1;
    renderResponse(data, clientMs, true);
  } catch (error) {
    if (error.name === "AbortError" && !cameraRunning) return;
    renderError(error);
  } finally {
    activeRequestController = null;
  }
}

function updateActualFps(completedAt) {
  if (lastCompletedAt !== null) {
    const instant = 1000 / Math.max(completedAt - lastCompletedAt, 1);
    smoothedFps = smoothedFps === 0 ? instant : smoothedFps * 0.72 + instant * 0.28;
  }
  lastCompletedAt = completedAt;
  elements.actualFps.textContent = smoothedFps.toFixed(1);
}

function renderResponse(data, clientMs, drawLive = true, updateLiveData = drawLive) {
  if (updateLiveData) latestData = data;
  elements.faceCount.textContent = data.count ?? 0;
  elements.frameCount.textContent = processedFrames;
  elements.latency.textContent = `${Number(data.latency_ms ?? clientMs).toFixed(1)} ms`;
  elements.inference.textContent = `${Number(data.inference_ms ?? 0).toFixed(1)} ms`;
  elements.detector.textContent = `${Number(data.detector_ms ?? 0).toFixed(1)} ms`;
  elements.processStatus.textContent = "Berhasil";
  setBadge(elements.state, data.count ? "Wajah ditemukan" : "Tidak ada wajah", data.count ? "success" : "neutral");
  if (drawLive) drawDetections(overlayContext, elements.overlay, data, elements.mirror.checked);
  renderFaceList(data.faces || []);
  lastJson = JSON.stringify(data, null, 2);
  elements.json.textContent = lastJson;
  renderDebug(data);
}

function renderError(error) {
  overlayContext.clearRect(0, 0, elements.overlay.width, elements.overlay.height);
  setBadge(elements.state, "API gagal", "error");
  elements.processStatus.textContent = "Gagal";
  elements.httpStatus.textContent = "Tidak terhubung";
  lastJson = JSON.stringify({ status: "error", message: error.message }, null, 2);
  elements.json.textContent = lastJson;
  setCameraMessage(`Deteksi gagal: ${error.message}`, "error");
}

function mapPoint(point, scaleX, scaleY, mirrored, canvasWidth) {
  const x = Number(point.x) * scaleX;
  return {
    x: mirrored ? canvasWidth - x : x,
    y: Number(point.y) * scaleY,
  };
}

function drawDetections(context, canvas, data, mirrored, clearCanvas = true) {
  if (clearCanvas) context.clearRect(0, 0, canvas.width, canvas.height);
  if (!data?.image_width || !data?.image_height || !Array.isArray(data.faces)) return;
  const scaleX = canvas.width / Number(data.image_width);
  const scaleY = canvas.height / Number(data.image_height);
  data.faces.forEach((face, index) => {
    const points = Array.isArray(face.polygon) && face.polygon.length >= 4
      ? face.polygon.map((point) => mapPoint(point, scaleX, scaleY, mirrored, canvas.width))
      : null;
    drawFaceShape(context, canvas, face, points, index, scaleX, scaleY, mirrored);
    if (elements.landmarks.checked) drawLandmarks(context, canvas, face.landmarks, scaleX, scaleY, mirrored);
  });
}

function drawFaceShape(context, canvas, face, points, index, scaleX, scaleY, mirrored) {
  const emotion = face.emotion || "Emosi belum tersedia";
  const emotionPart = face.emotion_confidence == null
    ? emotion
    : `${emotion} ${(Number(face.emotion_confidence) * 100).toFixed(0)}%`;
  const age = face.age_range ? `Usia ${face.age_range}` : "Usia belum tersedia";
  const label = `Wajah ${face.tracking_id ?? index + 1} | ${emotionPart} | ${age}`;

  context.save();
  context.lineWidth = Math.max(2.5, canvas.width / 300);
  context.strokeStyle = "#f36322";
  context.shadowColor = "rgba(243, 99, 34, 0.45)";
  context.shadowBlur = 10;
  let labelAnchor;
  if (points) {
    context.beginPath();
    context.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => context.lineTo(point.x, point.y));
    context.closePath();
    context.stroke();
    labelAnchor = points.reduce((best, point) => point.y < best.y ? point : best, points[0]);
  } else {
    const rawWidth = Number(face.w ?? face.width ?? 0);
    const rawHeight = Number(face.h ?? face.height ?? 0);
    const rawCenterX = Number.isFinite(Number(face.center_x))
      ? Number(face.center_x)
      : Number(face.x ?? 0) + rawWidth / 2;
    const rawCenterY = Number.isFinite(Number(face.center_y))
      ? Number(face.center_y)
      : Number(face.y ?? 0) + rawHeight / 2;
    let centerX = rawCenterX * scaleX;
    if (mirrored) centerX = canvas.width - centerX;
    const centerY = rawCenterY * scaleY;
    const width = rawWidth * scaleX;
    const height = rawHeight * scaleY;
    const angle = (mirrored ? -1 : 1) * Number(face.rotation_deg || 0) * Math.PI / 180;
    context.translate(centerX, centerY);
    context.rotate(angle);
    context.strokeRect(-width / 2, -height / 2, width, height);
    context.setTransform(1, 0, 0, 1, 0, 0);
    labelAnchor = { x: centerX - width / 2, y: centerY - height / 2 };
  }
  context.restore();
  drawLabel(context, canvas, label, labelAnchor.x, labelAnchor.y - 30);
}

function drawLabel(context, canvas, label, x, y) {
  context.save();
  context.font = `700 ${Math.max(13, canvas.width / 72)}px Inter, Arial, sans-serif`;
  const paddingX = 8;
  const height = 26;
  const width = Math.min(context.measureText(label).width + paddingX * 2, canvas.width - 8);
  const labelX = Math.max(4, Math.min(x, canvas.width - width - 4));
  const labelY = Math.max(4, Math.min(y, canvas.height - height - 4));
  context.fillStyle = "rgba(30, 29, 27, 0.90)";
  context.fillRect(labelX, labelY, width, height);
  context.fillStyle = "#ffffff";
  context.fillText(label, labelX + paddingX, labelY + 18, width - paddingX * 2);
  context.restore();
}

function drawLandmarks(context, canvas, landmarks, scaleX, scaleY, mirrored) {
  if (!landmarks) return;
  Object.values(landmarks).filter(Boolean).forEach((point) => {
    const mapped = mapPoint(point, scaleX, scaleY, mirrored, canvas.width);
    context.beginPath();
    context.arc(mapped.x, mapped.y, 3.5, 0, Math.PI * 2);
    context.fillStyle = "#2ee3ba";
    context.fill();
  });
}

function renderFaceList(faces) {
  if (!faces.length) {
    elements.faceList.innerHTML = '<div class="empty-state">Tidak ada wajah yang terdeteksi.</div>';
    return;
  }
  elements.faceList.innerHTML = faces.map((face, index) => {
    const probabilities = face.emotion_probabilities || {};
    const bars = ["Senang", "Sedih", "Netral", "Marah"].map((label) => {
      const value = Number(probabilities[label] || 0);
      return `<div class="probability-row"><span>${label}</span><div class="probability-track"><div class="probability-bar" style="width:${Math.min(100, value * 100).toFixed(1)}%"></div></div><strong>${(value * 100).toFixed(0)}%</strong></div>`;
    }).join("");
    return `<article class="face-card">
      <div class="face-card-head"><h4>Wajah ${face.tracking_id ?? index + 1}</h4><span class="badge ${face.emotion ? "success" : "warning"}">${face.emotion || "Model emosi belum ada"}</span></div>
      <div class="face-card-grid">
        <div><span>Confidence emosi</span><strong>${face.emotion_confidence == null ? "–" : `${(Number(face.emotion_confidence) * 100).toFixed(1)}%`}</strong></div>
        <div><span>Perkiraan usia</span><strong>${face.age_range ? `${face.age_range} tahun` : "–"}</strong></div>
        <div><span>Confidence wajah</span><strong>${(Number(face.face_confidence || 0) * 100).toFixed(1)}%</strong></div>
        <div><span>Arah kepala</span><strong>Roll ${Number(face.roll_deg || 0).toFixed(1)}° · Yaw ${Number(face.yaw_deg || 0).toFixed(1)}°</strong></div>
      </div>
      ${Object.keys(probabilities).length ? `<div class="probability-list">${bars}</div>` : ""}
    </article>`;
  }).join("");
}

function renderDebug(data) {
  const debug = {
    video: { width: elements.video.videoWidth, height: elements.video.videoHeight },
    overlayCanvas: { width: elements.overlay.width, height: elements.overlay.height },
    apiImage: { width: data.image_width, height: data.image_height },
    scale: {
      x: data.image_width ? elements.overlay.width / data.image_width : null,
      y: data.image_height ? elements.overlay.height / data.image_height : null,
    },
    mirrored: elements.mirror.checked,
    requestInProgress,
    firstFace: data.faces?.[0] || null,
  };
  elements.debug.textContent = JSON.stringify(debug, null, 2);
}

function resetResults() {
  latestData = null;
  sessionId = globalThis.crypto?.randomUUID?.() || `session-${Date.now()}`;
  processedFrames = 0;
  lastCompletedAt = null;
  smoothedFps = 0;
  overlayContext.clearRect(0, 0, elements.overlay.width, elements.overlay.height);
  elements.faceCount.textContent = "0";
  elements.frameCount.textContent = "0";
  elements.latency.textContent = "0 ms";
  elements.actualFps.textContent = "0.0";
  elements.inference.textContent = "0 ms";
  elements.detector.textContent = "0 ms";
  elements.faceList.innerHTML = '<div class="empty-state">Belum ada hasil deteksi.</div>';
  setBadge(elements.state, "Menunggu", "neutral");
  resetUploadResult({ clearPreview: true });
}

function captureSnapshot() {
  if (!stream) return;
  const canvas = document.createElement("canvas");
  canvas.width = elements.video.videoWidth;
  canvas.height = elements.video.videoHeight;
  const context = canvas.getContext("2d");
  if (elements.mirror.checked) {
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
  }
  context.drawImage(elements.video, 0, 0, canvas.width, canvas.height);
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.drawImage(elements.overlay, 0, 0, canvas.width, canvas.height);
  const link = document.createElement("a");
  link.download = `facevision-${Date.now()}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

async function handleUpload(event) {
  const file = event.target.files?.[0];
  if (!file) return;

  resetUploadResult();
  latestUploadedImageName = sanitizeFileName(file.name);

  try {
    validateUploadFile(file);
  } catch (error) {
    setUploadActionStatus(error.message, "error");
    setCameraMessage(error.message, "error");
    elements.imageInput.value = "";
    return;
  }

  try {
    clearLatestUploadSource();
    latestUploadDataUrl = await readFileAsDataUrl(file);

    elements.uploadPreview.hidden = false;
    elements.uploadPreview.classList.add("is-visible");
    elements.uploadPreview.style.removeProperty("display");
    elements.uploadPreview.src = latestUploadDataUrl;

    await waitForImageReady(elements.uploadPreview);

    elements.uploadPlaceholder.hidden = true;
    elements.uploadOverlay.hidden = false;
    elements.uploadWrapper.classList.add("has-image");
    elements.uploadWrapper.style.aspectRatio = `${elements.uploadPreview.naturalWidth} / ${elements.uploadPreview.naturalHeight}`;
    elements.uploadOverlay.width = elements.uploadPreview.naturalWidth;
    elements.uploadOverlay.height = elements.uploadPreview.naturalHeight;
    uploadContext.setTransform(1, 0, 0, 1, 0, 0);
    uploadContext.clearRect(0, 0, elements.uploadOverlay.width, elements.uploadOverlay.height);
  } catch (error) {
    latestImagePrediction = null;
    setDownloadButtonsEnabled(false);
    elements.uploadPreview.hidden = true;
    elements.uploadPreview.classList.remove("is-visible");
    elements.uploadPreview.removeAttribute("src");
    elements.uploadOverlay.hidden = true;
    elements.uploadPlaceholder.hidden = false;
    elements.uploadWrapper.classList.remove("has-image");
    setUploadActionStatus(`Gagal menampilkan gambar: ${error.message}`, "error");
    setCameraMessage(`Gagal menampilkan gambar: ${error.message}`, "error");
    elements.imageInput.value = "";
    return;
  }

  const form = new FormData();
  form.append("file", file);
  form.append("session_id", `upload-${Date.now()}`);
  form.append("analyze_emotion", String(elements.emotion.checked));
  form.append("analyze_age", String(elements.age.checked));
  form.append("tracking", "false");

  const startedAt = performance.now();
  setBadge(elements.state, "Memproses gambar", "warning");
  elements.processStatus.textContent = "Memproses";
  setUploadActionStatus("Gambar sedang dianalisis oleh API…", "processing");

  try {
    activeRequestController?.abort();
    activeRequestController = new AbortController();
    const response = await fetch("/api/detect", {
      method: "POST",
      body: form,
      signal: activeRequestController.signal,
    });
    const data = await response.json();
    const completedAt = performance.now();
    const clientMs = completedAt - startedAt;

    elements.httpStatus.textContent = `${response.status} ${response.statusText}`;
    elements.responseTime.textContent = `${clientMs.toFixed(1)} ms`;
    elements.detectionTime.textContent = new Date().toLocaleString("id-ID");

    if (!response.ok || data.status === "error") {
      throw new Error(data.detail || data.message || "Upload gambar gagal.");
    }

    latestImagePrediction = data;
    renderResponse(data, clientMs, false, false);
    drawDetections(uploadContext, elements.uploadOverlay, data, false);
    setDownloadButtonsEnabled(true);

    const faceMessage = Number(data.count || 0) > 0
      ? `${data.count} wajah ditemukan. Hasil gambar dan JSON siap diunduh.`
      : "Tidak ada wajah ditemukan. Gambar dengan keterangan tetap dapat diunduh.";
    setUploadActionStatus(faceMessage, Number(data.count || 0) > 0 ? "success" : "warning");
    setCameraMessage("Pengujian satu gambar selesai diproses.", "success");
  } catch (error) {
    latestImagePrediction = null;
    setDownloadButtonsEnabled(false);
    uploadContext.clearRect(0, 0, elements.uploadOverlay.width, elements.uploadOverlay.height);

    if (error.name !== "AbortError") {
      elements.processStatus.textContent = "Gagal";
      elements.httpStatus.textContent = "Gagal";
      lastJson = JSON.stringify({ status: "error", message: error.message }, null, 2);
      elements.json.textContent = lastJson;
      setBadge(elements.state, "Upload gagal", "error");
      setUploadActionStatus(`Gagal memproses gambar: ${error.message}`, "error");
      setCameraMessage(`Upload gagal: ${error.message}`, "error");
    }
  } finally {
    activeRequestController = null;
  }
}

function drawNoFaceMessage(context, canvas) {
  const text = "Tidak ada wajah yang terdeteksi";
  const fontSize = Math.max(18, Math.round(canvas.width * 0.024));
  context.save();
  context.font = `700 ${fontSize}px Inter, Arial, sans-serif`;
  context.textBaseline = "middle";
  const paddingX = 16;
  const boxHeight = fontSize + 24;
  const boxWidth = Math.min(context.measureText(text).width + paddingX * 2, canvas.width - 40);
  context.fillStyle = "rgba(30, 29, 27, 0.88)";
  context.fillRect(20, 20, boxWidth, boxHeight);
  context.fillStyle = "#ffffff";
  context.fillText(text, 20 + paddingX, 20 + boxHeight / 2, boxWidth - paddingX * 2);
  context.restore();
}

function downloadPredictionImage() {
  if (!latestImagePrediction || !elements.uploadPreview.complete || !elements.uploadPreview.naturalWidth) {
    setUploadActionStatus("Belum ada hasil prediksi yang dapat diunduh.", "error");
    return;
  }

  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = elements.uploadPreview.naturalWidth;
  exportCanvas.height = elements.uploadPreview.naturalHeight;
  const context = exportCanvas.getContext("2d", { alpha: false });
  context.drawImage(elements.uploadPreview, 0, 0, exportCanvas.width, exportCanvas.height);

  if (Array.isArray(latestImagePrediction.faces) && latestImagePrediction.faces.length > 0) {
    drawDetections(context, exportCanvas, latestImagePrediction, false, false);
  } else {
    drawNoFaceMessage(context, exportCanvas);
  }

  exportCanvas.toBlob((blob) => {
    if (!blob) {
      setUploadActionStatus("Gagal membuat file gambar hasil prediksi.", "error");
      return;
    }
    triggerBlobDownload(blob, `${latestUploadedImageName}-hasil-prediksi.png`);
    setUploadActionStatus("Gambar hasil prediksi berhasil diunduh.", "success");
  }, "image/png");
}

function downloadPredictionJson() {
  if (!latestImagePrediction) {
    setUploadActionStatus("Belum ada respons JSON yang dapat diunduh.", "error");
    return;
  }

  const blob = new Blob([JSON.stringify(latestImagePrediction, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  triggerBlobDownload(blob, `${latestUploadedImageName}-prediksi.json`);
  setUploadActionStatus("Respons JSON berhasil diunduh.", "success");
}

elements.start.addEventListener("click", startCamera);
elements.stop.addEventListener("click", stopCamera);
elements.snapshot.addEventListener("click", captureSnapshot);
elements.reset.addEventListener("click", resetResults);
elements.checkApi.addEventListener("click", checkApi);
elements.mirror.addEventListener("change", () => {
  elements.video.classList.toggle("mirrored", elements.mirror.checked);
  if (latestData) drawDetections(overlayContext, elements.overlay, latestData, elements.mirror.checked);
});
elements.landmarks.addEventListener("change", () => {
  if (latestData) drawDetections(overlayContext, elements.overlay, latestData, elements.mirror.checked);
  if (latestImagePrediction) drawDetections(uploadContext, elements.uploadOverlay, latestImagePrediction, false);
});
elements.copyJson.addEventListener("click", async () => {
  await navigator.clipboard.writeText(lastJson);
  elements.copyJson.textContent = "Tersalin";
  setTimeout(() => { elements.copyJson.textContent = "Salin JSON"; }, 1200);
});
elements.imageInput.addEventListener("change", handleUpload);
elements.downloadPrediction?.addEventListener("click", downloadPredictionImage);
elements.downloadPredictionJson?.addEventListener("click", downloadPredictionJson);
elements.video.addEventListener("loadedmetadata", syncCanvasSize);
elements.video.addEventListener("resize", syncCanvasSize);
window.addEventListener("beforeunload", () => {
  stopCamera();
  clearLatestUploadSource();
});
new ResizeObserver(() => {
  if (latestData) drawDetections(overlayContext, elements.overlay, latestData, elements.mirror.checked);
}).observe(elements.cameraWrapper);

setDownloadButtonsEnabled(false);
checkApi();
