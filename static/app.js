const $ = (id) => document.getElementById(id);

const state = {
  file: null,
  job: null,
  cues: [],
  cueJob: "",
  dirty: false,
  saveTimer: 0,
  pollTimer: 0,
  saving: null,
  hosted: false,
  objectUrl: "",
};

function clock(seconds) {
  seconds = Math.max(0, seconds || 0);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  const tail = secs.toFixed(1).padStart(4, "0");
  if (hours) return `${hours}:${String(minutes).padStart(2, "0")}:${tail}`;
  return `${minutes}:${tail}`;
}

function parseClock(value) {
  const match = String(value).trim().match(/^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$|^(\d+(?:\.\d+)?)$/);
  if (!match) return null;
  if (match[4] != null) return Number(match[4]);
  const hours = match[1] ? Number(match[1]) : 0;
  return hours * 3600 + Number(match[2]) * 60 + Number(match[3]);
}

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Something went wrong.");
  return data;
}

function showCompose() {
  stopPoll();
  $("compose").hidden = false;
  $("work").hidden = true;
  loadRecent();
}

function showWork() {
  $("compose").hidden = true;
  $("work").hidden = false;
}

function setBanner(node, message) {
  node.hidden = !message;
  node.textContent = message || "";
}

function selectedModel() {
  const picked = document.querySelector('input[name="model"]:checked');
  return picked ? picked.value : "accurate";
}

function describeFile(file) {
  if (!file) {
    $("drop-title").textContent = "Drop a file here";
    $("drop-note").textContent = state.hosted
      ? "or click to choose a video, up to 500 MB"
      : "or click to choose one from this Mac";
    return;
  }
  const mb = file.size / (1024 * 1024);
  $("drop-title").textContent = file.name;
  $("drop-note").textContent = `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB · click to change`;
}

async function loadRecent() {
  try {
    const jobs = await api("/api/jobs");
    const wrap = $("recent-wrap");
    const list = $("recent");
    list.replaceChildren();
    if (!jobs.length) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    for (const job of jobs) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = `#/job/${job.id}`;
      const name = document.createElement("span");
      name.textContent = job.title || "Untitled video";
      const meta = document.createElement("small");
      meta.textContent = statusLabel(job);
      link.append(name, meta);
      item.append(link);
      list.append(item);
    }
  } catch {
    $("recent-wrap").hidden = true;
  }
}

function statusLabel(job) {
  if (job.status === "done" && job.burned) return "Subtitled video ready";
  if (job.status === "review" || job.status === "done") return "Lines ready to review";
  if (job.status === "error") return "Needs another try";
  if (job.status === "rendering") return "Baking subtitles";
  return "In progress";
}

function stopPoll() {
  clearTimeout(state.pollTimer);
}

function watch(id) {
  stopPoll();
  if (!state.job || state.job.id !== id) {
    state.cueJob = "";
    state.cues = [];
  }
  const tick = async () => {
    if (!location.hash.endsWith(id)) return;
    try {
      let job = remembered(id);
      try {
        const remote = await api(`/api/jobs/${id}`);
        if (!job || !job.more) job = remote;
      } catch (error) {
        if (!job) throw error;
      }
      if (job.blob_url) state.blobUrl = job.blob_url;
      remember(job);
      renderJob(job);
      if (job.more) {
        $("work-stage").textContent = "Listening to the next part…";
        const next = await api(`/api/jobs/${id}/continue`, { method: "POST" });
        if (next.blob_url) state.blobUrl = next.blob_url;
        remember(next);
        renderJob(next);
        if (next.more) state.pollTimer = setTimeout(tick, 400);
        return;
      }
      if (job.status === "queued" || job.status === "running" || job.status === "rendering") {
        state.pollTimer = setTimeout(tick, 700);
      }
    } catch (error) {
      setBanner($("work-error"), error.message);
      state.pollTimer = setTimeout(tick, 1600);
    }
  };
  tick();
}

function baking(job) {
  return job.status === "rendering" || (job.status === "queued" && state.cues.length > 0 && state.cueJob === job.id);
}

function renderJob(job) {
  showWork();
  state.job = job;
  if (job.blob_url) state.blobUrl = job.blob_url;
  $("work-title").textContent = job.title || "Untitled video";
  $("work-stage").textContent = job.stage || "";
  setBanner($("work-error"), job.error);

  const fresh = !job.cues || job.cues.length === 0;
  const showReview = !fresh && job.status !== "error";
  $("progress-block").hidden = showReview;
  $("review").hidden = !showReview;
  $("error-actions").hidden = !(job.status === "error" && job.can_retry);

  if (!showReview) {
    if (job.status === "error" || job.status === "review") state.cueJob = "";
    const fill = $("bar-fill");
    const bar = $("bar");
    const downloading = /download/i.test(job.stage || "") && (job.progress || 0) < 0.22;
    bar.classList.toggle("indeterminate", downloading);
    fill.style.width = downloading ? "" : `${Math.round((job.progress || 0) * 100)}%`;
    const steps = [...$("steps").children];
    const active = (job.progress || 0) < 0.18 ? 0 : 1;
    steps.forEach((step, index) => {
      step.classList.toggle("now", index === active && job.status !== "error");
      step.classList.toggle("did", index < active && job.status !== "error");
    });
    return;
  }

  if (state.cueJob !== job.id) {
    state.cues = job.cues.map((cue) => ({ ...cue }));
    state.cueJob = job.id;
    state.dirty = false;
    buildCues();
    attachPlayer(job);
  }
  updateBake();
}

function remember(job) {
  if (!job || !job.id) return;
  try {
    sessionStorage.setItem(`ges:${job.id}`, JSON.stringify(job));
  } catch {
    /* the tab can still show the lines it already has */
  }
}

function remembered(id) {
  try {
    const raw = sessionStorage.getItem(`ges:${id}`);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function attachPlayer(job) {
  const video = $("player");
  const note = $("no-preview");
  $("caption").replaceChildren();
  const previewable = state.file && /\.(mp4|m4v|mov|webm)$/i.test(state.file.name);
  if (state.hosted && previewable) {
    video.hidden = false;
    note.hidden = true;
    if (!state.objectUrl) state.objectUrl = URL.createObjectURL(state.file);
    if (video.src !== state.objectUrl) video.src = state.objectUrl;
    return;
  }
  if (job.can_preview) {
    video.hidden = false;
    note.hidden = true;
    const next = `/api/jobs/${job.id}/media`;
    if (video.getAttribute("src") !== next) {
      video.src = next;
    }
  } else {
    video.hidden = true;
    video.removeAttribute("src");
    note.hidden = false;
  }
}

function buildCues() {
  const list = $("cues");
  list.replaceChildren();
  state.cues.forEach((cue, index) => list.append(cueNode(cue, index)));
}

function cueNode(cue, index) {
  const row = document.createElement("article");
  row.className = "cue";

  const times = document.createElement("div");
  times.className = "cue-times";
  times.append(timeField(cue, index, "start"), timeField(cue, index, "end"));

  const text = document.createElement("textarea");
  text.value = cue.text || "";
  text.rows = 2;
  text.setAttribute("aria-label", `Subtitle ${index + 1}`);
  text.addEventListener("input", () => {
    state.cues[index].text = text.value;
    fit(text);
    paintCaption();
    markDirty();
  });

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "remove";
  remove.textContent = "Remove";
  remove.addEventListener("click", () => {
    state.cues.splice(index, 1);
    buildCues();
    paintCaption();
    markDirty();
  });

  row.append(times, text, remove);
  requestAnimationFrame(() => fit(text));
  return row;
}

function timeField(cue, index, field) {
  const input = document.createElement("input");
  input.className = "time";
  input.value = clock(cue[field]);
  input.setAttribute("aria-label", field === "start" ? "Start time" : "End time");
  input.addEventListener("change", () => {
    const parsed = parseClock(input.value);
    if (parsed == null || Number.isNaN(parsed)) {
      input.classList.add("bad");
      input.value = clock(state.cues[index][field]);
      return;
    }
    input.classList.remove("bad");
    state.cues[index][field] = parsed;
    input.value = clock(parsed);
    markDirty();
  });
  const jump = () => {
    const video = $("player");
    if (!video || video.hidden) return;
    const start = Number(state.cues[index].start) || 0;
    if (Math.abs(video.currentTime - start) > 0.05) video.currentTime = start;
  };
  input.addEventListener("focus", jump);
  input.addEventListener("click", jump);
  return input;
}

function fit(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = `${textarea.scrollHeight}px`;
}

function markDirty() {
  state.dirty = true;
  $("save-state").textContent = "Saving…";
  updateBake();
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => saveCues().catch((error) => {
    $("save-state").textContent = error.message;
  }), 450);
}

async function saveCues() {
  if (!state.job) return;
  const payload = state.cues.map((cue) => ({ ...cue }));
  const run = api(`/api/jobs/${state.job.id}/cues`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cues: payload }),
  });
  state.saving = run;
  try {
    const job = await run;
    if (state.saving !== run) return;
    state.job.cues_hash = job.cues_hash;
    state.job.burned = job.burned;
    state.job.status = job.status;
    state.dirty = false;
    $("save-state").textContent = state.hosted ? "Edits saved" : "Edits saved on this Mac";
    remember({ ...state.job, cues: payload });
    updateBake();
  } catch (error) {
    if (!state.hosted) throw error;
    if (state.saving !== run) return;
    state.dirty = false;
    $("save-state").textContent = "Edits kept in this tab";
    remember({ ...state.job, cues: payload });
    updateBake();
  }
}

function updateBake() {
  const job = state.job;
  const button = $("bake");
  if (!job) return;
  if (baking(job)) {
    button.disabled = true;
    button.textContent = "Baking the video…";
    return;
  }
  button.disabled = false;
  button.textContent = job.burned && !state.dirty ? "Download video" : "Bake subtitles into the video";
  const locked = baking(job);
  $("add-cue").disabled = locked;
  document.querySelectorAll("#cues textarea, #cues .time, #cues .remove").forEach((node) => {
    node.disabled = locked;
  });
}

function srtStamp(seconds) {
  const ms = Math.max(0, Math.round((seconds || 0) * 1000));
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor((ms % 3600000) / 60000);
  const secs = Math.floor((ms % 60000) / 1000);
  const milli = ms % 1000;
  const pad = (value, width = 2) => String(value).padStart(width, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(secs)},${pad(milli, 3)}`;
}

function cuesToSrt(cues) {
  const blocks = [];
  let number = 1;
  for (const cue of cues) {
    const text = (cue.text || "").trim();
    if (!text) continue;
    blocks.push(`${number}\n${srtStamp(cue.start)} --> ${srtStamp(cue.end)}\n${text}\n`);
    number += 1;
  }
  return blocks.join("\n");
}

function downloadBlob(filename, blob) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function bake() {
  const job = state.job;
  if (!job) return;
  if (!state.hosted && job.burned && !state.dirty) {
    window.location.href = `/api/jobs/${job.id}/video.mp4`;
    return;
  }
  clearTimeout(state.saveTimer);
  try {
    await saveCues();
    $("bake").disabled = true;
    $("bake").textContent = "Baking the video…";
    if (state.hosted && state.blobUrl && (!state.file || state.file.size > 4.5 * 1024 * 1024)) {
      const response = await fetch("/api/bake-link", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ blob_url: state.blobUrl, cues: state.cues }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || "The subtitled video could not be created.");
      const link = document.createElement("a");
      link.href = data.url;
      link.download = `${job.title || "video"}.en.mp4`;
      document.body.append(link);
      link.click();
      link.remove();
      updateBake();
      return;
    }
    if (state.hosted) {
      if (!state.file) {
        throw new Error("Choose the video file again to bake it. The subtitles can still be downloaded.");
      }
      const body = new FormData();
      body.append("file", state.file);
      body.append("cues", JSON.stringify(state.cues));
      const response = await fetch("/api/bake", { method: "POST", body });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || "The subtitled video could not be created.");
      }
      downloadBlob(`${job.title || "video"}.en.mp4`, await response.blob());
      updateBake();
      return;
    }
    await api(`/api/jobs/${job.id}/render`, { method: "POST" });
    watch(job.id);
  } catch (error) {
    setBanner($("work-error"), error.message);
    updateBake();
  }
}

function paintCaption() {
  const video = $("player");
  const caption = $("caption");
  caption.replaceChildren();
  if (!video || video.hidden) return;
  const time = video.currentTime || 0;
  const cue = state.cues.find((item) => item.text.trim() && time >= item.start && time < item.end);
  if (!cue) return;
  const span = document.createElement("span");
  span.textContent = cue.text;
  caption.append(span);
  document.querySelectorAll(".cue").forEach((row, index) => {
    const item = state.cues[index];
    row.classList.toggle("on", Boolean(item && time >= item.start && time < item.end));
  });
}

function addCue() {
  const video = $("player");
  const start = video && !video.hidden ? video.currentTime || 0 : 0;
  state.cues.push({ start, end: start + 2.5, text: "" });
  state.cues.sort((a, b) => a.start - b.start);
  buildCues();
  markDirty();
  const boxes = $("cues").querySelectorAll("textarea");
  const last = boxes[boxes.length - 1];
  if (last) last.focus();
}

async function submitForm(event) {
  event.preventDefault();
  setBanner($("form-error"), "");
  const url = $("url").value.trim();
  if (!state.file && !url) {
    setBanner($("form-error"), "Add a video file or a link.");
    return;
  }
  if (state.hosted && state.file && state.file.size > 500 * 1024 * 1024) {
    setBanner($("form-error"), "This live site accepts videos up to 500 MB.");
    return;
  }
  const body = new FormData();
  const button = $("start");
  button.disabled = true;
  const previousLabel = button.textContent;
  try {
    if (state.hosted && state.file) {
      button.textContent = "Uploading…";
      const stored = await uploadHostedFile(state.file, (percent) => {
        button.textContent = `Uploading… ${Math.round(percent)}%`;
      });
      state.blobUrl = stored.url;
      body.append("blob_url", stored.url);
      body.append("upload_title", state.file.name || "video");
      body.append("bytes", String(state.file.size));
    } else if (state.file) body.append("file", state.file);
    else if (url) body.append("url", url);
    body.append("model", selectedModel());
    button.textContent = "Listening…";
    const job = await api("/api/jobs", { method: "POST", body });
    remember(job);
    location.hash = `#/job/${job.id}`;
  } catch (error) {
    setBanner($("form-error"), error.message);
  } finally {
    button.disabled = false;
    button.textContent = previousLabel;
  }
}

async function blobError(response) {
  const data = await response.json().catch(() => ({}));
  const message = data.error && data.error.message ? data.error.message : data.error;
  return typeof message === "string" ? message : "The video did not upload.";
}

async function uploadHostedFile(file, onProgress) {
  const safeName = (file.name || "video.mp4").replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80) || "video.mp4";
  const token = await api("/api/blob", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pathname: safeName, contentType: file.type || "application/octet-stream" }),
  });
  const headers = {
    authorization: `Bearer ${token.clientToken}`,
    "x-api-version": "13",
    "x-vercel-blob-store-id": token.storeId,
    "x-vercel-blob-access": "public",
    "x-content-type": file.type || "application/octet-stream",
  };
  const pathname = encodeURIComponent(safeName);
  if (file.size <= 8 * 1024 * 1024) {
    const response = await fetch(`https://vercel.com/api/blob/?pathname=${pathname}`, {
      method: "PUT",
      headers: { ...headers, "x-content-length": String(file.size) },
      body: file,
    });
    if (!response.ok) throw new Error(await blobError(response));
    if (onProgress) onProgress(100);
    return response.json();
  }
  const createdResponse = await fetch(`https://vercel.com/api/blob/mpu?pathname=${pathname}`, {
    method: "POST",
    headers: { ...headers, "x-mpu-action": "create" },
  });
  if (!createdResponse.ok) throw new Error(await blobError(createdResponse));
  const created = await createdResponse.json();
  const parts = [];
  const partSize = 8 * 1024 * 1024;
  let sent = 0;
  let partNumber = 1;
  for (let offset = 0; offset < file.size; offset += partSize) {
    const slice = file.slice(offset, Math.min(file.size, offset + partSize));
    const partResponse = await fetch(`https://vercel.com/api/blob/mpu?pathname=${pathname}`, {
      method: "POST",
      headers: {
        ...headers,
        "x-mpu-action": "upload",
        "x-mpu-key": encodeURIComponent(created.key),
        "x-mpu-upload-id": created.uploadId,
        "x-mpu-part-number": String(partNumber),
        "x-content-length": String(slice.size),
      },
      body: slice,
    });
    if (!partResponse.ok) throw new Error(await blobError(partResponse));
    const part = await partResponse.json();
    parts.push({ etag: part.etag, partNumber });
    sent += slice.size;
    if (onProgress) onProgress((sent / file.size) * 100);
    partNumber += 1;
  }
  const doneResponse = await fetch(`https://vercel.com/api/blob/mpu?pathname=${pathname}`, {
    method: "POST",
    headers: {
      ...headers,
      "x-mpu-action": "complete",
      "x-mpu-key": encodeURIComponent(created.key),
      "x-mpu-upload-id": created.uploadId,
      "content-type": "application/json",
    },
    body: JSON.stringify(parts),
  });
  if (!doneResponse.ok) throw new Error(await blobError(doneResponse));
  return doneResponse.json();
}

function route() {
  const match = location.hash.match(/^#\/job\/([a-f0-9]{12})$/);
  if (!match) {
    state.cueJob = "";
    showCompose();
    return;
  }
  showWork();
  watch(match[1]);
}

$("compose-form").addEventListener("submit", submitForm);
$("file").addEventListener("change", () => {
  state.file = $("file").files[0] || null;
  describeFile(state.file);
});

const drop = $("drop");
["dragenter", "dragover"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("over");
  });
});
["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("over");
  });
});
drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (!file) return;
  state.file = file;
  describeFile(file);
});

$("player").addEventListener("timeupdate", paintCaption);
$("bake").addEventListener("click", bake);
$("add-cue").addEventListener("click", addCue);
$("srt").addEventListener("click", async (event) => {
  event.preventDefault();
  if (!state.job) return;
  try {
    clearTimeout(state.saveTimer);
    await saveCues();
    if (state.hosted) {
      const body = cuesToSrt(state.cues);
      if (!body.trim()) throw new Error("There are no subtitle lines yet.");
      downloadBlob(`${state.job.title || "video"}.en.srt`, new Blob([body], { type: "application/x-subrip" }));
      return;
    }
    window.location.href = `/api/jobs/${state.job.id}/subtitles.srt`;
  } catch (error) {
    setBanner($("work-error"), error.message);
  }
});
$("retry").addEventListener("click", async () => {
  if (!state.job) return;
  try {
    state.cueJob = "";
    await api(`/api/jobs/${state.job.id}/retry`, { method: "POST" });
    watch(state.job.id);
  } catch (error) {
    setBanner($("work-error"), error.message);
  }
});

document.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  const tag = event.target && event.target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || event.target.isContentEditable) return;
  const video = $("player");
  if (!video || video.hidden || $("review").hidden) return;
  event.preventDefault();
  if (video.paused) video.play();
  else video.pause();
});

window.addEventListener("hashchange", route);
api("/api/health").then((health) => {
  state.hosted = Boolean(health.hosted);
  if (state.hosted) {
    $("fine").textContent = "Videos up to 500 MB and about an hour. The live site uses a smaller speech model than the Mac app, so read the lines before you bake them.";
    if (!state.file) describeFile(null);
  }
  if (!health.ok) setBanner($("form-error"), "ffmpeg is missing, so videos can’t be read yet.");
}).catch(() => {});
route();
