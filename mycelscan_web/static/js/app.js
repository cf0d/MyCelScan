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
let aborter = null;     // lets Cancel stop an in-flight request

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

function pickFile(file) {
  clearAlert();
  picked = file;
  $("pickName").textContent = file.name;
  $("pickSub").textContent =
    `${formatBytes(file.size)} · ${file.name.toLowerCase().endsWith(".exe")
      ? "Windows executable" : "File"} · ready to scan`;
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
// ---------------------------------------------------------------

const phases = ["ph1", "ph2", "ph3", "ph4", "ph5"];

function resetPhases() {
  phases.forEach((id) => {
    $(id).classList.remove("is-done", "is-active");
    $(id + "t").textContent = "";
  });
  $("scanBar").style.width = "0%";
  $("scanPct").textContent = "0%";
  $("scanImage").hidden = true;
  $("scanImagePlaceholder").hidden = false;
  $("scanDims").textContent = "—";
  $("scanBytes").textContent = "—";
}

function markPhase(index, state, seconds) {
  const el = $(phases[index]);
  el.classList.remove("is-active", "is-done");
  if (state) el.classList.add(state);
  if (seconds !== undefined) {
    $(phases[index] + "t").textContent = `${seconds.toFixed(1)} s`;
  }
  const pct = Math.round(((index + (state === "is-done" ? 1 : 0.5)) / phases.length) * 100);
  $("scanBar").style.width = `${pct}%`;
  $("scanPct").textContent = `${pct}%`;
}

async function scanFile(file) {
  showView("scanning", "Scanning › Scan a file", "Scanning file");
  resetPhases();

  $("scanName").textContent = file.name;
  $("scanSub").textContent =
    `${formatBytes(file.size)} · started ${new Date().toLocaleTimeString([], {hour: "numeric", minute: "2-digit"})}`;

  // Walk the first phases while the request is in flight. The real
  // timings replace these as soon as the server answers.
  markPhase(0, "is-active");
  const walk = [
    setTimeout(() => { markPhase(0, "is-done", 0.1); markPhase(1, "is-active"); }, 220),
    setTimeout(() => { markPhase(1, "is-done", 0.2); markPhase(2, "is-active"); }, 520),
    setTimeout(() => { markPhase(2, "is-active"); }, 900),
  ];

  const payload = new FormData();
  payload.append("file", file);

  aborter = new AbortController();

  try {
    const response = await fetch("/scan", {
      method: "POST", body: payload, signal: aborter.signal,
    });
    const data = await response.json();
    walk.forEach(clearTimeout);

    if (!response.ok) {
      if (data.error === "invalid_format") {
        backToUpload();
        showAlert("Invalid file format.", data.message);
      } else {
        backToUpload();
        showAlert("Scan failed.", data.error || "Something went wrong.");
      }
      return;
    }

    // Real timings from the server.
    const t = data.timings;
    markPhase(0, "is-done", t.validate_ms / 1000);
    markPhase(1, "is-done", t.validate_ms / 1000);
    markPhase(2, "is-done", t.render_ms / 1000);
    markPhase(3, "is-done", t.render_ms / 1000);
    markPhase(4, "is-done", t.classify_ms / 1000);

    $("scanImage").src = data.preview;
    $("scanImage").hidden = false;
    $("scanImagePlaceholder").hidden = true;
    $("scanDims").textContent = `${data.width} × ${data.height} px`;
    $("scanRowNote").textContent =
      `Row = ${data.width} bytes · darker = lower byte value`;
    $("scanBytes").textContent = `${groupDigits(data.filesize)} bytes`;

    setTimeout(() => showResult(data), 420);

  } catch (err) {
    walk.forEach(clearTimeout);
    if (err.name === "AbortError") {
      backToUpload();
      return;
    }
    backToUpload();
    showAlert("Couldn't reach the server.", "Is app.py still running?");
  } finally {
    aborter = null;
  }
}

$("scanBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  if (picked) scanFile(picked);
});

$("cancelBtn").addEventListener("click", () => {
  if (aborter) aborter.abort(); else backToUpload();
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

function showResult(data) {
  const isMalware = data.verdict === "Malware";

  const banner = $("banner");
  banner.className = "verdict-banner " + (isMalware ? "is-malware" : "is-benign");
  $("bannerIcon").innerHTML = isMalware ? SHIELD_ALERT : SHIELD_OK;

  $("verdictTitle").textContent = isMalware ? "Malware detected" : "No malware found";
  $("verdictText").innerHTML = isMalware
    ? `<span class="mono">${data.filename}</span> matches patterns the model learned from known malware.<br>Do not run this file.`
    : `<span class="mono">${data.filename}</span> looks like a benign program. Its image matches patterns of safe software in the training data.`;

  $("confidenceBig").textContent = `${data.confidence.toFixed(1)}%`;

  // what the model saw
  $("fullImage").src = data.preview;
  $("fullDims").textContent = `${data.width} × ${data.height}`;
  $("inputImage").src = data.model_input;
  $("inputCap").textContent = `Resized to ${data.input_size}, values scaled 0–1`;

  // the winning class is shown first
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

  $("readNote").textContent = data.interpretation;
  $("savedChip").hidden = !data.recorded;

  // file details
  $("dName").textContent = data.filename;
  $("dSize").textContent =
    `${formatBytes(data.filesize)} (${groupDigits(data.filesize)} bytes)`;
  $("dType").textContent = data.filetype;
  $("dHash").textContent = data.sha256 || "—";
  $("dWhen").textContent =
    `${new Date().toLocaleString([], {day:"numeric", month:"short", year:"numeric", hour:"numeric", minute:"2-digit"})} · ${(data.timings.total_ms / 1000).toFixed(1)} s`;
  $("dModel").textContent =
    `v${data.model_version}${data.model_arch ? " (" + data.model_arch + ")" : ""}`;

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
  refreshRecent();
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
      return `<div class="recent-row">
                <span class="name"></span>
                <span class="tag ${malware ? "tag-malware" : "tag-benign"}">${label}</span>
              </div>`;
    }).join("");
    // set names as text so a file name can never inject markup
    list.querySelectorAll(".recent-row .name").forEach((el, i) => {
      el.textContent = rows[i].fileName;
    });
  } catch (err) {
    /* leave the panel as it is */
  }
}
