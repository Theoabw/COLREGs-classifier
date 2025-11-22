const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse");
const sampleBtn = document.getElementById("sample");
const results = document.getElementById("results");
const statusEl = document.getElementById("status");

const setStatus = (text) => {
  statusEl.textContent = text;
};

const createCardShell = (name) => {
  const card = document.createElement("div");
  card.className = "result-card";
  card.innerHTML = `
    <div class="card-head">
      <p class="file-name">${name}</p>
      <div class="badges">
        <span class="badge">Queued.</span>
      </div>
    </div>
    <p class="span">Running inference.</p>
  `;
  return card;
};

const addAudioPreview = (card, preview) => {
  const { url, name } = preview;
  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = url;
  audio.className = "audio-preview";
  audio.title = `Preview: ${name}`;

  const controls = document.createElement("div");
  controls.className = "audio-controls";
  const playBtn = document.createElement("button");
  playBtn.className = "audio-btn";
  playBtn.textContent = "Play";
  playBtn.addEventListener("click", () => audio.play());

  const pauseBtn = document.createElement("button");
  pauseBtn.className = "audio-btn secondary";
  pauseBtn.textContent = "Pause";
  pauseBtn.addEventListener("click", () => audio.pause());

  controls.appendChild(playBtn);
  controls.appendChild(pauseBtn);

  card.appendChild(audio);
  card.appendChild(controls);
};

const renderDetections = (container, detections) => {
  const detList = document.createElement("div");
  detList.className = "det-list";

  detections.forEach((det) => {
    const pct = Math.round(det.confidence * 100);
    const detEl = document.createElement("div");
    detEl.className = "det";
    detEl.innerHTML = `
      <div class="det-header">
        <div class="det-headings">
          <p class="det-title">${det.human_label}</p>
          <p class="pattern">${det.pattern || "Pattern unknown"}</p>
          <p class="span">Window ${det.window_idx} - ${det.span_seconds[0]}s to ${det.span_seconds[1]}s</p>
        </div>
        <div class="confidence">
          <span class="conf-label">Confidence</span>
          <span class="conf-value">${pct}%</span>
        </div>
      </div>
      <div class="bar" style="width:${Math.max(pct, 6)}%;"></div>
    `;
    detList.appendChild(detEl);
  });

  container.appendChild(detList);
};

const renderCams = (container, cams) => {
  if (!cams.length) return;
  const grid = document.createElement("div");
  grid.className = "cam-grid";

  cams.forEach((cam) => {
    const camEl = document.createElement("div");
    camEl.className = "cam";
    camEl.innerHTML = `
      <img src="${cam.image}" alt="Grad-CAM for ${cam.human_label}" loading="lazy" />
      <div class="cam-caption">${cam.human_label} - ${Math.round(cam.confidence * 100)}% - window ${cam.window_idx}</div>
    `;
    grid.appendChild(camEl);
  });

  container.appendChild(grid);
};

const isBackgroundDetection = (det) => {
  const label = (det?.label || "").toLowerCase();
  const human = (det?.human_label || "").toLowerCase();
  return label === "0_background" || human.includes("background");
};

const renderCard = (card, data) => {
  const detections = data.detections || [];
  const nonBackgroundDetections = detections.filter((det) => !isBackgroundDetection(det));
  const cams = (data.cam_images || []).filter((cam) => !isBackgroundDetection(cam));

  card.innerHTML = `
    <div class="card-head">
      <p class="file-name">${data.file_name}</p>
      <div class="badges">
        <span class="badge">${data.duration_seconds}s</span>
        <span class="badge">threshold ${data.threshold}</span>
        <span class="badge">stride ${data.window_stride}s</span>
      </div>
    </div>
  `;

  if (nonBackgroundDetections.length) {
    renderDetections(card, nonBackgroundDetections);
  } else {
    const empty = document.createElement("p");
    empty.className = "span";
    empty.textContent = "No whistle detected — ambient/background noise only.";
    card.appendChild(empty);
  }

  renderCams(card, cams);
};

const renderError = (card, message) => {
  card.innerHTML = `
    <div class="card-head">
      <p class="file-name">Error</p>
      <div class="badges"><span class="badge">failed</span></div>
    </div>
    <p class="error">${message}</p>
  `;
};

const analyzeFile = async (file) => {
  const card = createCardShell(file.name);
  results.prepend(card);
  const preview = { url: URL.createObjectURL(file), name: file.name };

  const form = new FormData();
  form.append("file", file);

  setStatus(`Analyzing ${file.name}...`);

  try {
    const res = await fetch("/api/infer", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Request failed (${res.status})`);
    }
    const data = await res.json();
    renderCard(card, data);
    addAudioPreview(card, preview);
  } catch (err) {
    renderError(card, err.message);
  } finally {
    setStatus("Ready - drop audio to analyze.");
  }
};

const handleFiles = async (fileList) => {
  if (!fileList.length) return;
  const files = Array.from(fileList);
  for (const file of files) {
    await analyzeFile(file);
  }
};

let cachedSamples = null;

const loadSample = async () => {
  try {
    setStatus("Fetching sample audio...");
    if (!cachedSamples) {
      const listRes = await fetch("/api/sample-files");
      const listData = await listRes.json();
      cachedSamples = listData.files || [];
    }
    if (!cachedSamples.length) {
      throw new Error("No sample sounds available on the server.");
    }
    const sample = cachedSamples[Math.floor(Math.random() * cachedSamples.length)];
    const fileRes = await fetch(`/api/sample/${encodeURIComponent(sample.name)}`);
    if (!fileRes.ok) throw new Error("Failed to download sample audio.");
    const blob = await fileRes.blob();
    const file = new File([blob], sample.name, { type: blob.type || "audio/wav" });
    await handleFiles([file]);
  } catch (err) {
    setStatus(`Sample load failed: ${err.message}`);
  } finally {
    setStatus("Ready - drop audio to analyze.");
  }
};

dropzone.addEventListener("click", () => fileInput.click());
browseBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation(); // prevent bubbling to dropzone
  fileInput.click();
});
sampleBtn.addEventListener("click", (e) => {
  e.preventDefault();
  e.stopPropagation();
  loadSample();
});

fileInput.addEventListener("change", (e) => {
  handleFiles(e.target.files);
  fileInput.value = "";
});

["dragenter", "dragover"].forEach((event) =>
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((event) =>
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  handleFiles(files);
});
