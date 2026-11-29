const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("preview");
const fileMeta = document.getElementById("fileMeta");
const allowAnyFile = document.getElementById("allowAnyFile");
const thresholdSlider = document.getElementById("threshold");
const thresholdVal = document.getElementById("thresholdVal");
const barMarker = document.getElementById("barMarker");
const markerLabel = document.getElementById("markerLabel");
const predictBtn = document.getElementById("predictBtn");
const copyCurlBtn = document.getElementById("copyCurlBtn");
const verdictEl = document.getElementById("verdict");
const mStatus = document.getElementById("mStatus");
const mProb = document.getElementById("mProb");
const mLatency = document.getElementById("mLatency");
const barFill = document.getElementById("barFill");
const rawJson = document.getElementById("rawJson");
const historyBody = document.getElementById("historyBody");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

let selectedFile = null;
let lastProbability = null;
let runCount = 0;

async function checkHealth() {
  const dot = document.getElementById("healthDot");
  const text = document.getElementById("healthText");
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      dot.className = "dot ok";
      text.textContent = `Healthy | API Default: ${data.threshold}`;
    } else {
      dot.className = "dot err";
      text.textContent = "Unhealthy";
    }
  } catch {
    dot.className = "dot err";
    text.textContent = "API Unreachable";
  }
}

function renderVerdict(probability, threshold) {
  const isDefect = probability >= threshold;
  const label = isDefect ? "DEFECT" : "NOT DEFECTED";
  verdictEl.className = `verdict ${isDefect ? "defect" : "ok"}`;
  verdictEl.textContent = label;
  barFill.style.width = `${Math.min(probability * 100, 100)}%`;
  barFill.style.background = isDefect ? "var(--danger)" : "var(--success)";
  return label;
}

function updateThresholdUI(val) {
  const num = parseFloat(val);
  const formatted = num.toFixed(2);
  thresholdSlider.value = formatted;
  thresholdVal.textContent = formatted;
  barMarker.style.left = `${num * 100}%`;
  markerLabel.textContent = `Threshold: ${formatted}`;

  // Re-evaluate the last prediction live as the user drags the slider
  if (lastProbability !== null) {
    renderVerdict(lastProbability, num);
  }
}

thresholdSlider.addEventListener("input", (e) => updateThresholdUI(e.target.value));
document.querySelectorAll(".presets button").forEach((btn) => {
  btn.addEventListener("click", () => updateThresholdUI(btn.dataset.t));
});

allowAnyFile.addEventListener("change", () => {
  fileInput.accept = allowAnyFile.checked ? "" : "image/*";
});

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  predictBtn.disabled = false;
  const kb = (file.size / 1024).toFixed(1);
  fileMeta.textContent = `${file.name} (${kb} KB, ${file.type || "unknown type"})`;
  if (file.type.startsWith("image/")) {
    preview.src = URL.createObjectURL(file);
    preview.style.display = "inline-block";
  } else {
    preview.style.display = "none";
  }
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  handleFile(e.dataTransfer.files[0]);
});

copyCurlBtn.addEventListener("click", async () => {
  const fname = selectedFile ? selectedFile.name : "sample.jpeg";
  const cmd = `curl -X POST "${window.location.origin}/predict" -F "file=@${fname}"`;
  await navigator.clipboard.writeText(cmd);
  copyCurlBtn.textContent = "Copied!";
  setTimeout(() => (copyCurlBtn.textContent = "Copy curl"), 1500);
});

function addHistoryRow(entry) {
  if (runCount === 0) historyBody.innerHTML = "";
  runCount += 1;
  const pillClass = entry.ok ? (entry.label === "DEFECT" ? "defect" : "ok") : "err";
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${runCount}</td>
    <td>${entry.filename}</td>
    <td>${entry.threshold}</td>
    <td>${entry.probability}</td>
    <td><span class="pill ${pillClass}">${entry.label}</span></td>
    <td>${entry.status}</td>
    <td>${entry.latency}</td>
  `;
  historyBody.prepend(tr);
}

clearHistoryBtn.addEventListener("click", () => {
  runCount = 0;
  historyBody.innerHTML =
    '<tr><td colspan="7" class="empty-row">No tests run in this session yet.</td></tr>';
});

predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  predictBtn.disabled = true;
  predictBtn.textContent = "Running...";

  // Sends ONLY "file" so your existing /predict endpoint works untouched
  const formData = new FormData();
  formData.append("file", selectedFile);

  const activeThreshold = parseFloat(thresholdSlider.value);
  const t0 = performance.now();

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const clientMs = (performance.now() - t0).toFixed(1);
    const data = await res.json();

    mStatus.textContent = res.status;
    rawJson.textContent = JSON.stringify(data, null, 2);

    if (res.ok) {
      lastProbability = Number(data.probability);
      const label = renderVerdict(lastProbability, activeThreshold);
      const latency = data.latency_ms !== undefined ? `${data.latency_ms} ms` : `${clientMs} ms`;

      mProb.textContent = `${(lastProbability * 100).toFixed(2)}%`;
      mLatency.textContent = latency;

      addHistoryRow({
        ok: true,
        filename: selectedFile.name,
        threshold: activeThreshold.toFixed(2),
        probability: lastProbability.toFixed(4),
        label,
        status: res.status,
        latency,
      });
    } else {
      lastProbability = null;
      verdictEl.className = "verdict error";
      verdictEl.textContent = `HTTP ${res.status} — ${data.detail || "Request Rejected"}`;
      mProb.textContent = "—";
      mLatency.textContent = `${clientMs} ms`;
      barFill.style.width = "0%";

      addHistoryRow({
        ok: false,
        filename: selectedFile.name,
        threshold: activeThreshold.toFixed(2),
        probability: "—",
        label: "ERROR",
        status: res.status,
        latency: `${clientMs} ms`,
      });
    }
  } catch (err) {
    lastProbability = null;
    verdictEl.className = "verdict error";
    verdictEl.textContent = "Network Error";
    rawJson.textContent = JSON.stringify({ error: String(err) }, null, 2);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Run Prediction";
  }
});

checkHealth();