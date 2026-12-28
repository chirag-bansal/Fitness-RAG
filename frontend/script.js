const API_BASE = "http://localhost:8000";

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const modelSelect = document.getElementById("model-select");
const kSlider = document.getElementById("k-slider");
const kValue = document.getElementById("k-value");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const chatMessages = document.getElementById("chat-messages");
const emptyState = document.getElementById("empty-state");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");

kSlider.addEventListener("input", () => (kValue.textContent = kSlider.value));

// ---------- Health check ----------

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();

    if (data.ollama_running) {
      statusDot.className = "status-dot ok";
      statusText.textContent = "Backend & Ollama running";
    } else {
      statusDot.className = "status-dot err";
      statusText.textContent = "Ollama not detected — run `ollama serve`";
    }

    // This runs every 15 seconds, so keep whichever model the user picked.
    const chosen = modelSelect.value;
    modelSelect.innerHTML = "";
    const models = data.available_models && data.available_models.length
      ? data.available_models
      : ["llama3.1", "mistral", "phi3", "gemma2"];
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      modelSelect.appendChild(opt);
    });
    if (models.includes(chosen)) modelSelect.value = chosen;
  } catch (err) {
    statusDot.className = "status-dot err";
    statusText.textContent = "Backend unreachable — is it running on :8000?";
  }
}

// ---------- Documents ----------

async function loadDocuments() {
  try {
    const res = await fetch(`${API_BASE}/documents`);
    const docs = await res.json();
    docList.innerHTML = "";
    docs.forEach((doc) => {
      const li = document.createElement("li");
      li.className = "doc-item";
      const name = document.createElement("span");
      name.className = "name";
      name.title = doc.filename;
      name.textContent = doc.filename;
      li.appendChild(name);
      const delBtn = document.createElement("button");
      delBtn.textContent = "✕";
      delBtn.title = "Remove document";
      delBtn.onclick = () => deleteDocument(doc.doc_id);
      li.appendChild(delBtn);
      docList.appendChild(li);
    });
  } catch (err) {
    // backend unreachable; health check already reports this
  }
}

async function deleteDocument(docId) {
  await fetch(`${API_BASE}/documents/${docId}`, { method: "DELETE" });
  loadDocuments();
}

async function uploadFiles(files) {
  if (!files.length) return;
  const formData = new FormData();
  for (const file of files) formData.append("files", file);

  uploadStatus.innerHTML = `<span>Uploading & embedding ${files.length} file(s)...</span>`;

  try {
    const res = await fetch(`${API_BASE}/documents/upload`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    uploadStatus.innerHTML = "";
    data.results.forEach((r) => {
      const line = document.createElement("div");
      line.className = r.status === "ingested" ? "ok" : "err";
      if (r.status === "ingested") line.textContent = `✓ ${r.filename} — ${r.chunks} chunks`;
      else if (r.status === "skipped") line.textContent = `– ${r.filename} skipped (${r.reason})`;
      else line.textContent = `✗ ${r.filename}: ${r.reason}`;
      uploadStatus.appendChild(line);
    });
    loadDocuments();
  } catch (err) {
    uploadStatus.innerHTML = `<span class="err">Upload failed: ${err}</span>`;
  }
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  uploadFiles(fileInput.files);
  fileInput.value = ""; // so picking the same file again still triggers an upload
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));

// ---------- Chat ----------

function addMessage(role, text, sources = null) {
  emptyState.style.display = "none";

  const msg = document.createElement("div");
  msg.className = `message ${role}`;
  msg.textContent = text;
  chatMessages.appendChild(msg);

  if (sources && sources.length) {
    const srcWrap = document.createElement("div");
    srcWrap.className = "sources";
    sources.forEach((s) => {
      const tag = document.createElement("span");
      tag.className = "source-tag";
      tag.textContent = s;
      srcWrap.appendChild(tag);
    });
    chatMessages.appendChild(srcWrap);
  }

  chatMessages.scrollTop = chatMessages.scrollHeight;
  return msg;
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = chatInput.value.trim();
  if (!question) return;

  addMessage("user", question);
  chatInput.value = "";
  sendBtn.disabled = true;

  const loadingMsg = addMessage("assistant loading", "Thinking...");

  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        k: parseInt(kSlider.value, 10),
        model: modelSelect.value || null,
      }),
    });

    loadingMsg.remove();

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      addMessage("assistant", `Error: ${err.detail || res.statusText}`);
    } else {
      const data = await res.json();
      addMessage("assistant", data.answer, data.sources);
    }
  } catch (err) {
    loadingMsg.remove();
    addMessage("assistant", `Couldn't reach the backend: ${err}`);
  } finally {
    sendBtn.disabled = false;
  }
});

// ---------- Init ----------

checkHealth();
loadDocuments();
setInterval(checkHealth, 15000);
