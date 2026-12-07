/* ===================================================================
   MycelScan — scan page behaviour.

   The page holds three views: choosing a file, scanning, and the
   result. They are swapped in place rather than loaded as separate
   pages, so the rendered image stays on screen throughout.
   =================================================================== */

const $ = (id) => document.getElementById(id);

const views = {
  upload:   $("viewUpload"),
  scanning: $("viewScanning"),
  result:   $("viewResult"),
};

const crumb   = $("crumb");
const heading = $("heading");

const dropzone  = $("dropzone");
const fileInput = $("fileInput");
const fileCard  = $("fileCard");

const alertBox = $("alertBox");

let picked = null;      // the File chosen but not yet scanned
let aborter = null;     // the upload in progress, while it can still be cancelled

// ---------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function groupDigits(n) {
  return n.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function showView(name, crumbText, headingText) {
  Object.values(views).forEach((v) => { v.hidden = true; });
  views[name].hidden = false;
  crumb.textContent = crumbText;
  heading.textContent = headingText;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function showAlert(title, text) {
  $("alertTitle").textContent = title;
  $("alertText").textContent = text;
  alertBox.hidden = false;
  dropzone.classList.add("is-bad");
}

function clearAlert() {
  alertBox.hidden = true;
  dropzone.classList.remove("is-bad");
}

// ---------------------------------------------------------------
// Choosing a file
// ---------------------------------------------------------------

const MAX_BYTES = Number(dropzone.dataset.maxBytes) || 1024 * 1024 * 1024;

// Quick checks in the browser so obvious mistakes show at once.
// The server repeats every check - these are only for speed.
function pickFile(file) {
  clearAlert();
  if (!file.name.toLowerCase().endsWith(".exe")) {
    clearPick();
    showAlert("Invalid file format.",
      `${file.name} can't be scanned. MycelScan only accepts Windows executable files (.exe). Choose an .exe file and try again.`);
    return;
  }
  if (file.size === 0) {
    clearPick();
    showAlert("Empty file.", `${file.name} is 0 bytes, so there is nothing to scan.`);
    return;
  }
  if (file.size > MAX_BYTES) {
    clearPick();
    showAlert("File too large.",
      `${file.name} is ${formatBytes(file.size)}. The limit is ${formatBytes(MAX_BYTES)}.`);
    return;
  }
  picked = file;
  $("pickName").textContent = file.name;
  $("pickSub").textContent = `${formatBytes(file.size)} · Windows executable · ready to scan`;
  fileCard.hidden = false;
}

function clearPick() {
  picked = null;
  fileCard.hidden = true;
  fileInput.value = "";
}

$("chooseBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) pickFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((name) => {
  dropzone.addEventListener(name, (e) => {
    e.preventDefault();
    dropzone.classList.add("is-hot");
  });
});

["dragleave", "drop"].forEach((name) => {
  dropzone.addEventListener(name, (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-hot");
  });
});

dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) pickFile(e.dataTransfer.files[0]);
});

window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

$("removeBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  clearPick();
});

$("alertClose").addEventListener("click", clearAlert);

// ---------------------------------------------------------------
// Scanning
//
// What is real here:
//   * the upload bar - it follows the browser's own upload progress;
//   * every step time - measured by the server and sent back.
// The server does all five steps in one go (usually well under a
// second), so while it works the steps show as "in progress" together
// and then fill in with their measured times. Nothing is delayed or
// animated on a timer.
// ---------------------------------------------------------------

const phases = ["ph1", "ph2", "ph3", "ph4", "ph5"];
const phaseDefaults = {};
phases.forEach((id) => { phaseDefaults[id] = $(id + "sub").textContent; });

let lastResult = null;

function formatMs(ms) {
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

function setPhase(index, state, text, ms) {
  const id = phases[index];
  const el = $(id);
  el.classList.remove("is-active", "is-done");
  if (state) el.classList.add(state);
  if (text !== undefined) $(id + "sub").textContent = text;
  $(id + "t").textContent = ms === undefined ? "" : formatMs(ms);
}

function setBar(pct, label, indeterminate) {
  $("scanBar").classList.toggle("is-indeterminate", !!indeterminate);
  $("scanBar").style.width = indeterminate ? "100%" : `${pct}%`;
  $("scanPct").textContent = label;
}

function resetScanView() {
  phases.forEach((id, i) => setPhase(i, null, phaseDefaults[id]));
  setBar(0, "0%");
  $("scanImage").hidden = true;
  $("scanImagePlaceholder").hidden = false;
  $("scanImagePlaceholder").textContent = "The image appears once the server has read the file.";
  $("scanDims").textContent = "—";
  $("scanBytes").textContent = "—";
  $("scanRowNote").textContent = "Row = bytes · darker = lower byte value";
  $("scanNote").textContent = "";
  $("cancelBtn").hidden = false;
  $("cancelBtn").disabled = false;
  $("cancelBtn").textContent = "Cancel upload";
  $("viewResultBtn").hidden = true;
}

function scanFile(file) {
  showView("scanning", "Scanning › Scan a file", "Scanning file");
  resetScanView();

  $("scanName").textContent = file.name;
  $("scanSub").textContent =
    `${formatBytes(file.size)} · started ${new Date().toLocaleTimeString([], {hour: "numeric", minute: "2-digit"})}`;

  const payload = new FormData();
  payload.append("file", file);

  const xhr = new XMLHttpRequest();
  aborter = xhr;
  xhr.open("POST", "/scan");
  xhr.responseType = "json";

  setPhase(0, "is-active", "Uploading to the local server…");

  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const pct = Math.round((e.loaded / e.total) * 100);
    setBar(pct, `Uploading ${pct}%`);
  };

  xhr.upload.onload = () => {
    // From here the server has the file; the request can't be undone.
    aborter = null;
    setBar(100, "Processing", true);
    phases.forEach((_, i) => setPhase(i, "is-active"));
    setPhase(0, "is-active", "Checking the MZ / PE header");
    $("cancelBtn").disabled = true;
    $("cancelBtn").textContent = "Processing — can't be cancelled now";
  };

  xhr.onload = () => {
    aborter = null;
    const data = xhr.response || {};
    if (xhr.status !== 200) {
      backToUpload();
      showAlert(data.title || "Scan failed.",
                data.message || data.error || "Something went wrong.");
      return;
    }
    finishScan(data);
  };

  xhr.onerror = () => {
    aborter = null;
    backToUpload();
    showAlert("Couldn't reach the server.", "Is app.py still running?");
  };

  xhr.onabort = () => {
    aborter = null;
    backToUpload();
  };

  xhr.send(payload);
}

function finishScan(data) {
  const t = data.timings;
  setBar(100, "100%");
  setPhase(0, "is-done", `Valid ${data.filetype} (MZ and PE headers found)`, t.validate_ms);
  setPhase(1, "is-done", `${groupDigits(data.filesize)} bytes read into memory`, t.read_ms);
  setPhase(2, "is-done", `Width chosen from file size: ${data.width} px`, t.render_ms);
  setPhase(3, "is-done",
    `Resized to ${data.input_size}, 3 channels, ImageNet normalization`, t.preprocess_ms);
  setPhase(4, "is-done",
    `${data.model_arch} v${data.model_version} on ${data.device}`, t.infer_ms);

  $("scanImage").src = data.preview;
  $("scanImage").hidden = false;
  $("scanImagePlaceholder").hidden = true;
  $("scanDims").textContent = `${data.width} × ${data.height} px`;
  $("scanRowNote").textContent = `Row = ${data.width} bytes · darker = lower byte value`;
  $("scanBytes").textContent = `${groupDigits(data.filesize)} bytes`;

  $("scanNote").textContent = `Finished in ${formatMs(t.total_ms)} (measured on the server).`;
  $("cancelBtn").hidden = true;
  $("viewResultBtn").hidden = false;
  $("viewResultBtn").focus();
  lastResult = data;
  refreshRecent();
}

$("scanBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  if (picked) scanFile(picked);
});

$("cancelBtn").addEventListener("click", () => {
  if (aborter) aborter.abort(); else backToUpload();
});

$("viewResultBtn").addEventListener("click", () => {
  if (lastResult) showResult(lastResult);
});

function backToUpload() {
  showView("upload", "Scanning", "Scan a file");
  clearPick();
}

// ---------------------------------------------------------------
// Result
// ---------------------------------------------------------------

const SHIELD_ALERT = `<svg width="27" height="27" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`;
const SHIELD_OK = `<svg width="27" height="27" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`;

// Builds "<mono>name</mono> rest of sentence" without ever treating the
// file name as HTML - a file can be called anything, including markup.
function sentenceWithName(el, name, rest) {
  el.textContent = "";
  const span = document.createElement("span");
  span.className = "mono";
  span.textContent = name;
  el.appendChild(span);
  rest.forEach((part) => {
    if (part === "<br>") el.appendChild(document.createElement("br"));
    else el.appendChild(document.createTextNode(part));
  });
}

function showResult(data) {
  const isMalware = data.verdict === "Malware";

  const banner = $("banner");
  banner.className = "verdict-banner " + (isMalware ? "is-malware" : "is-benign");
  $("bannerIcon").innerHTML = isMalware ? SHIELD_ALERT : SHIELD_OK;

  $("verdictTitle").textContent = isMalware ? "Malware detected" : "No malware found";
  if (isMalware) {
    sentenceWithName($("verdictText"), data.filename,
      [" matches patterns the model learned from known malware.", "<br>", "Do not run this file."]);
  } else {
    sentenceWithName($("verdictText"), data.filename,
      [" looks like a benign program. Its image matches patterns of benign software in the training data."]);
  }

  $("confidenceBig").textContent = `${data.confidence.toFixed(1)}%`;

  // what the model saw
  $("fullImage").src = data.preview;
  $("fullDims").textContent = `${data.width} × ${data.height}`;
  $("inputImage").src = data.model_input;
  $("inputCap").textContent =
    `Resized to ${data.input_size}, gray copied to 3 channels, ImageNet normalization`;

  // the winning class is shown first; labels come from the server's
  // class order (Benign = 0, Malware = 1), never from position
  const first  = isMalware ? "Malware" : "Benign";
  const second = isMalware ? "Benign" : "Malware";
  $("barLabel1").textContent = first;
  $("barLabel2").textContent = second;
  $("barFill1").className = "bar-fill " + (isMalware ? "is-malware" : "is-benign");
  $("barFill2").className = "bar-fill " + (isMalware ? "is-benign" : "is-malware");
  $("barPct1").textContent = `${data.scores[first].toFixed(1)}%`;
  $("barPct2").textContent = `${data.scores[second].toFixed(1)}%`;
  $("barFill1").style.width = "0%";
  $("barFill2").style.width = "0%";
  requestAnimationFrame(() => {
    $("barFill1").style.width = `${data.scores[first]}%`;
    $("barFill2").style.width = `${Math.max(data.scores[second], 0.6)}%`;
  });

  $("readNote").textContent =
    "These are the two probabilities from the model's softmax output. They add up to 100% " +
    "and show how strongly the model leans each way; they are not a guarantee.";

  const saved = $("savedChip");
  saved.hidden = !data.recorded;
  if (data.result_id) saved.href = `/history/${data.result_id}`;

  // file details
  $("dName").textContent = data.filename;
  $("dSize").textContent =
    `${formatBytes(data.filesize)} (${groupDigits(data.filesize)} bytes)`;
  $("dType").textContent = data.filetype;
  $("dHash").textContent = data.sha256 || "—";
  const when = data.scanned_at ? new Date(data.scanned_at) : new Date();
  $("dWhen").textContent =
    `${when.toLocaleString([], {day:"numeric", month:"short", year:"numeric", hour:"numeric", minute:"2-digit"})} · ${formatMs(data.timings.total_ms)}`;
  $("dModel").textContent = `v${data.model_version} (${data.model_arch})`;

  // what to do next
  const advice = $("adviceList");
  advice.innerHTML = "";
  if (isMalware) {
    [
      "Do not open or run the file.",
      "Delete it from your device or hand it to your IT/security team.",
      "If you believe this is a mistake, ask an analyst to review the scan.",
    ].forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      advice.appendChild(li);
    });
    advice.hidden = false;
    $("cautionBox").hidden = true;
    $("nextHead").hidden = false;
  } else {
    advice.hidden = true;
    $("cautionBox").hidden = false;
    $("nextHead").hidden = true;
  }

  showView("result", "Scanning › Scan a file", "Scan result");
}

$("againBtn").addEventListener("click", backToUpload);

// ---------------------------------------------------------------
// Recent scans panel
// ---------------------------------------------------------------

async function refreshRecent() {
  try {
    const rows = await (await fetch("/api/recent")).json();
    const list = $("recentList");
    if (!rows.length) return;
    list.innerHTML = rows.map((r) => {
      const malware = r.classification === "MALWARE";
      const label = malware ? "Malware" : "Benign";
      return `<a class="recent-row" href="/history/${Number(r.resultID)}">
                <span class="name"></span>
                <span class="tag ${malware ? "tag-malware" : "tag-benign"}">${label}</span>
              </a>`;
    }).join("");
    // set names as text so a file name can never inject markup
    list.querySelectorAll(".recent-row .name").forEach((el, i) => {
      el.textContent = rows[i].fileName;
    });
  } catch (err) {
    /* leave the panel as it is */
  }
}
