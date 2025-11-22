const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse");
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
        <span class="badge">Queued…</span>
      </div>
    </div>
    <p class="span">Running inference…</p>
  `;
  return card;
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
        <p class="det-title">${det.human_label}</p>
        <div class="confidence">
          <span>${pct}%</span>
        </div>
      </div>
      <div class="bar" style="width:${Math.max(pct, 6)}%;"></div>
      <p class="span">Window ${det.window_idx} · ${det.span_seconds[0]}s – ${det.span_seconds[1]}s</p>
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
      <div class="cam-caption">${cam.human_label} · ${Math.round(cam.confidence * 100)}% · window ${cam.window_idx}</div>
    `;
    grid.appendChild(camEl);
  });

  container.appendChild(grid);
};

const renderCard = (card, data) => {
  const safeDetections = data.detections?.length
    ? data.detections
    : [{ human_label: "No whistle detected (background / ambient)", confidence: 1, span_seconds: [0, data.duration_seconds], window_idx: 0 }];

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

  renderDetections(card, safeDetections);
  renderCams(card, data.cam_images || []);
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
  } catch (err) {
    renderError(card, err.message);
  } finally {
    setStatus("Ready — drop audio to analyze.");
  }
};

const handleFiles = async (fileList) => {
  if (!fileList.length) return;
  const files = Array.from(fileList);
  for (const file of files) {
    await analyzeFile(file);
  }
};

dropzone.addEventListener("click", () => fileInput.click());
browseBtn.addEventListener("click", () => fileInput.click());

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
