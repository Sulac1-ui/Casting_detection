const $ = (id) => document.getElementById(id);
let selectedFile = null, lastProb = null, runCount = 0;

async function checkHealth() {
  try {
    const res = await fetch("/health"), data = await res.json();
    const ok = res.ok && data.model_loaded;
    $("healthDot").className = `dot ${ok ? "ok" : "err"}`;
    $("healthText").textContent = ok ? `API Ready • Default ${data.threshold}` : "Model Offline";
  } catch {
    $("healthDot").className = "dot err";
    $("healthText").textContent = "API Offline";
  }
}

function renderVerdict(prob, thresh) {
  const isDefect = prob >= thresh;
  $("verdict").className = `verdict ${isDefect ? "defect" : "ok"}`;
  $("verdict").textContent = isDefect ? "DEFECT DETECTED — Rejected" : "NOT DEFECTED — Passed QA";
  $("barFill").style.width = `${Math.min(prob * 100, 100)}%`;
  $("barFill").style.background = isDefect ? "#dc2626" : "#059669";
  return isDefect ? "DEFECT" : "NOT DEFECTED";
}

function setThreshold(val) {
  const num = parseFloat(val), fmt = num.toFixed(2);
  $("threshold").value = $("thresholdVal").textContent = fmt;
  $("barMarker").style.left = `${num * 100}%`;
  $("markerLabel").textContent = `Threshold: ${fmt}`;
  if (lastProb !== null) renderVerdict(lastProb, num);
}

function setGradcam(b64, msg) {
  $("gradcamImg").hidden = !b64;
  $("gradcamPlaceholder").hidden = Boolean(b64);
  if (b64) $("gradcamImg").src = `data:image/png;base64,${b64}`;
  else $("gradcamPlaceholder").textContent = msg;
}

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  $("predictBtn").disabled = false;
  $("fileMeta").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  const isImg = file.type.startsWith("image/");
  $("origImg").hidden = !isImg;
  $("origPlaceholder").hidden = isImg;
  if (isImg) $("origImg").src = URL.createObjectURL(file);
  else $("origPlaceholder").textContent = "Non-image file selected";
  setGradcam(null, "Click Run Inspection to evaluate");
}

function addRow(r) {
  if (runCount === 0) $("historyBody").innerHTML = "";
  runCount += 1;
  const cls = r.ok ? (r.label === "DEFECT" ? "defect" : "ok") : "err";
  $("historyBody").insertAdjacentHTML(
    "afterbegin",
    `<tr><td>${runCount}</td><td>${r.file}</td><td>${r.thresh}</td><td>${r.prob}</td><td><span class="pill ${cls}">${r.label}</span></td><td>${r.status}</td><td>${r.lat}</td></tr>`
  );
}

$("threshold").addEventListener("input", (e) => setThreshold(e.target.value));
document.querySelectorAll(".segmented button").forEach((b) => b.addEventListener("click", () => setThreshold(b.dataset.t)));
$("allowAnyFile").addEventListener("change", (e) => ($("fileInput").accept = e.target.checked ? "" : "image/*"));
$("dropzone").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
$("dropzone").addEventListener("dragover", (e) => { e.preventDefault(); $("dropzone").classList.add("dragover"); });
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
$("dropzone").addEventListener("drop", (e) => { e.preventDefault(); $("dropzone").classList.remove("dragover"); handleFile(e.dataTransfer.files[0]); });
$("clearHistoryBtn").addEventListener("click", () => { runCount = 0; $("historyBody").innerHTML = '<tr><td colspan="7" class="table-empty">No inspections run in this session yet.</td></tr>'; });

$("copyCurlBtn").addEventListener("click", async () => {
  const name = selectedFile ? selectedFile.name : "sample.jpeg";
  await navigator.clipboard.writeText(`curl -X POST "${location.origin}/predict" -F "file=@${name}"`);
  $("copyCurlBtn").textContent = "Copied!";
  setTimeout(() => ($("copyCurlBtn").textContent = "Copy cURL"), 1400);
});

$("predictBtn").addEventListener("click", async () => {
  if (!selectedFile) return;
  $("predictBtn").disabled = true;
  $("predictBtn").textContent = "Inspecting...";

  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("threshold", $("threshold").value);

  const thresh = parseFloat($("threshold").value), t0 = performance.now();
  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    const clientMs = (performance.now() - t0).toFixed(1), data = await res.json();
    $("mStatus").textContent = res.status;
    $("rawJson").textContent = JSON.stringify(data.gradcam_base64 ? { ...data, gradcam_base64: `<${data.gradcam_base64.length} chars>` } : data, null, 2);

    if (res.ok) {
      lastProb = Number(data.probability);
      const label = renderVerdict(lastProb, thresh);
      const lat = data.latency_ms !== undefined ? `${data.latency_ms} ms` : `${clientMs} ms`;
      $("mProb").textContent = `${(lastProb * 100).toFixed(2)}%`;
      $("mLatency").textContent = lat;
      setGradcam(data.gradcam_base64, "No defect detected — part passed");
      addRow({ ok: true, file: selectedFile.name, thresh: thresh.toFixed(2), prob: lastProb.toFixed(4), label, status: res.status, lat });
    } else {
      lastProb = null;
      $("verdict").className = "verdict error";
      $("verdict").textContent = `HTTP ${res.status} — ${data.detail || "Rejected"}`;
      $("mProb").textContent = "—";
      $("mLatency").textContent = `${clientMs} ms`;
      $("barFill").style.width = "0%";
      setGradcam(null, "Inspection rejected");
      addRow({ ok: false, file: selectedFile.name, thresh: thresh.toFixed(2), prob: "—", label: "ERROR", status: res.status, lat: `${clientMs} ms` });
    }
  } catch (err) {
    lastProb = null;
    $("verdict").className = "verdict error";
    $("verdict").textContent = "Network Error";
    $("rawJson").textContent = JSON.stringify({ error: String(err) }, null, 2);
  } finally {
    $("predictBtn").disabled = false;
    $("predictBtn").textContent = "Run Inspection";
  }
});

setThreshold($("threshold").value);
checkHealth();
