const modelSelect = document.getElementById("modelSelect");
const thresholdRange = document.getElementById("thresholdRange");
const thresholdValue = document.getElementById("thresholdValue");
const segmentBtn = document.getElementById("segmentBtn");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const statusBar = document.getElementById("statusBar");
const resultsSection = document.getElementById("resultsSection");
const metricsBar = document.getElementById("metricsBar");

const originalPreview = document.getElementById("originalPreview");
const maskPreview = document.getElementById("maskPreview");
const overlayPreview = document.getElementById("overlayPreview");
const origDims = document.getElementById("origDims");
const downloadMask = document.getElementById("downloadMask");
const downloadOverlay = document.getElementById("downloadOverlay");

const metricModel = document.getElementById("metricModel");
const metricCoverage = document.getElementById("metricCoverage");
const metricTime = document.getElementById("metricTime");
const metricDevice = document.getElementById("metricDevice");

let selectedImageDataUrl = null;

function setStatus(message, type = "info") {
  if (!message) {
    statusBar.className = "status-bar hidden";
    statusBar.textContent = "";
    return;
  }
  statusBar.className = `status-bar ${type}`;
  statusBar.textContent = message;
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error("Failed to load available models.");
    const data = await res.json();

    modelSelect.innerHTML = "";
    data.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = m.available ? m.display : `${m.display} (no checkpoint)`;
      opt.disabled = !m.available;
      modelSelect.appendChild(opt);
    });

    const firstAvailable = data.models.find((m) => m.available);
    if (firstAvailable) {
      modelSelect.value = firstAvailable.key;
    } else {
      setStatus("No trained checkpoints found in checkpoints/. Train a model first.", "error");
    }
  } catch (err) {
    setStatus(err.message, "error");
  }
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus("Please select a valid image file (JPG, PNG, WEBP).", "error");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    selectedImageDataUrl = e.target.result;
    originalPreview.src = selectedImageDataUrl;
    originalPreview.onload = () => {
      origDims.textContent = `${originalPreview.naturalWidth} × ${originalPreview.naturalHeight}`;
    };

    maskPreview.removeAttribute("src");
    overlayPreview.removeAttribute("src");
    downloadMask.removeAttribute("href");
    downloadOverlay.removeAttribute("href");
    resultsSection.classList.remove("hidden");
    metricsBar.classList.add("hidden");
    segmentBtn.disabled = !modelSelect.value;
    setStatus("");
  };
  reader.readAsDataURL(file);
}

async function runSegmentation() {
  if (!selectedImageDataUrl || !modelSelect.value) return;

  segmentBtn.disabled = true;
  setStatus("Running segmentation...", "loading");

  try {
    const res = await fetch("/api/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: selectedImageDataUrl,
        model: modelSelect.value,
        threshold: parseFloat(thresholdRange.value),
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Segmentation failed.");
    }

    maskPreview.src = data.mask;
    overlayPreview.src = data.overlay;
    downloadMask.href = data.mask;
    downloadOverlay.href = data.overlay;

    metricModel.textContent = data.model;
    metricCoverage.textContent = `${data.foreground_pct.toFixed(1)}%`;
    metricTime.textContent = `${data.inference_ms.toFixed(1)} ms`;
    metricDevice.textContent = data.device;
    metricsBar.classList.remove("hidden");
    setStatus("");
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    segmentBtn.disabled = false;
  }
}

thresholdRange.addEventListener("input", () => {
  thresholdValue.textContent = parseFloat(thresholdRange.value).toFixed(2);
});

dropZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFile(e.target.files[0]);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});

segmentBtn.addEventListener("click", runSegmentation);

loadModels();
