const form = document.querySelector("#upload");
const input = document.querySelector("#pdfs");
const drop = document.querySelector(".drop");
const selected = document.querySelector("#selection");
const feedback = document.querySelector("#error");
const jobs = document.querySelector("#jobs");
const state = {queued:"Bekliyor",processing:"İşleniyor",completed:"Tamamlandı",
  review:"İnceleme gerekli",failed:"Başarısız",skipped:"Atlandı"};
const labels = {rag_markdown:"Kaynaklı RAG Markdown indir",rag_json:"Kaynaklı RAG JSON",preservation:"Koruma JSON",clean_markdown:"Temiz Markdown indir",markdown:"Ham Markdown",json:"JSON",manifest:"Manifest",audit:"Denetim",cleaned:"Temiz JSON",rag:"RAG adayları"};
const counts = {EXPORTED:"çıktı",NEEDS_REVIEW:"inceleme",FAILED:"hata",
  PENDING:"bekliyor",REQUESTING:"istekte",RENDERED:"render",API_COMPLETED:"yanıt"};
const node = (tag, value) => {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
};
const source = document.querySelector("#source");
const keyField = document.querySelector("#key-field");
const keyInput = document.querySelector("#key");
const driveLinks = document.querySelector("#drive-links");
const driveClient = document.querySelector("#drive-client");
const driveToken = document.querySelector("#drive-token");
const driveFiles = document.querySelector("#drive-files");
const driveStatus = document.querySelector("#drive-status");
const driveMore = document.querySelector("#drive-more");
const driveSelection = document.querySelector("#drive-selection");
const driveSelectionCount = document.querySelector("#drive-selection-count");
const driveSelectionList = document.querySelector("#drive-selection-list");
let googleToken = null;
let nextDrivePage = null;
let providerLoaded = false;
let providerLoading = false;
const pickedDrive = new Map();

function showDriveSelection() {
  driveSelection.hidden = !pickedDrive.size;
  driveSelectionCount.textContent = pickedDrive.size + " Drive PDF’si seçili.";
  driveSelectionList.replaceChildren(...Array.from(pickedDrive.values(), name => node("li", name)));
}

function clearDriveSelection() {
  pickedDrive.clear();
  for (const box of driveFiles.querySelectorAll("input")) box.checked = false;
  showDriveSelection();
}
document.querySelector("#drive-clear").addEventListener("click", clearDriveSelection);

async function send(url, method, body, json = false) {
  const headers = {"X-Pdf2RAG":"upload"};
  const response = await fetch(url, {
    method,
    headers: json ? {...headers, "Content-Type":"application/json"} : headers,
    body: json ? JSON.stringify(body) : body,
  });
  if (response.status === 204) return;
  const value = await response.json();
  if (!response.ok) throw new Error(typeof value.detail === "string" ? value.detail : "Yükleme başarısız.");
  return value;
}
fetch("/api/settings").then(r => r.json()).then(settings => {
  keyField.hidden = settings.nvidia_configured;
  keyInput.required = !settings.nvidia_configured;
  if (settings.google_client_id) driveClient.value = settings.google_client_id;
}).catch(() => {});

source.addEventListener("change", () => {
  const drive = source.value === "drive";
  document.querySelector("#local-source").hidden = drive;
  document.querySelector("#drive-source").hidden = !drive;
  input.required = !drive;
  if (!drive || providerLoaded || providerLoading) return;
  const script = document.createElement("script");
  script.src = "https://accounts.google.com/gsi/client";
  providerLoading = true;
  script.onload = () => { providerLoaded = true; providerLoading = false; };
  script.onerror = () => { providerLoading = false; };
  document.head.append(script);
});

async function showDriveFiles(page = null) {
  try {
    const result = await send("/api/drive/files", "POST", {token:googleToken, page}, true);
    if (!page) driveFiles.replaceChildren();
    for (const file of result.files) {
      const link = "https://drive.google.com/file/d/" + encodeURIComponent(file.id) + "/view" +
        (file.resourceKey ? "?resourcekey=" + encodeURIComponent(file.resourceKey) : "");
      const label = node("label", "");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = pickedDrive.has(link);
      box.addEventListener("change", () => {
        if (box.checked) pickedDrive.set(link, file.name);
        else pickedDrive.delete(link);
        showDriveSelection();
      });
      label.append(box, node("span", file.name));
      driveFiles.append(label);
    }
    driveFiles.hidden = !driveFiles.childElementCount;
    nextDrivePage = result.nextPageToken;
    driveMore.hidden = !nextDrivePage;
    driveStatus.textContent = driveFiles.hidden ? "Drive’da erişilebilir PDF bulunamadı." : "Kuyruğa eklemek istediğiniz dosyaları seçin.";
  } catch (error) {
    driveStatus.textContent = error.message;
  }
}
document.querySelector("#drive-connect").addEventListener("click", () => {
  const clientId = driveClient.value.trim();
  if (!clientId) {
    document.querySelector("#drive-configuration").open = true;
    driveStatus.textContent = "İlk bağlantı için Google OAuth istemci kimliği gerekli.";
    driveClient.focus();
    return;
  }
  if (!providerLoaded) {
    driveStatus.textContent = "Google oturumu henüz yüklenmedi. Paylaşılan PDF bağlantısını da kullanabilirsiniz.";
    return;
  }
  google.accounts.oauth2.initTokenClient({
    client_id: clientId,
    scope: "https://www.googleapis.com/auth/drive.readonly",
    callback: result => {
      if (!result.access_token) { driveStatus.textContent = "Google Drive bağlantısı tamamlanmadı."; return; }
      googleToken = result.access_token;
      clearDriveSelection();
      showDriveFiles();
    },
    error_callback: () => { driveStatus.textContent = "Google oturum penceresi açılamadı veya kapatıldı."; },
  }).requestAccessToken();
});
driveMore.addEventListener("click", async () => {
  driveMore.disabled = true;
  try { if (nextDrivePage) await showDriveFiles(nextDrivePage); }
  finally { driveMore.disabled = false; }
});
input.addEventListener("change", () => {
  selected.replaceChildren(...Array.from(input.files, file => node("li", file.name)));
});
drop.addEventListener("dragover", event => {
  event.preventDefault();
  drop.classList.add("drag");
});
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("drag");
  const link = (event.dataTransfer.getData("text/uri-list") || event.dataTransfer.getData("text/plain")).trim();
  if (!event.dataTransfer.files.length && link.startsWith("https://drive.google.com/")) {
    source.value = "drive";
    source.dispatchEvent(new Event("change"));
    driveLinks.value = [driveLinks.value.trim(), link].filter(Boolean).join("\n");
    return;
  }
  input.files = event.dataTransfer.files;
  input.dispatchEvent(new Event("change"));
});
function show(list, files, id) {
  const rows = files.map((file, index) => {
    const row = node("li", "");
    row.append(node("strong", file.name));
    const metrics = Object.entries(file.counts).map(([key, value]) => value + " " + counts[key]);
    if (file.audit_findings) metrics.push(file.audit_findings + " denetim bulgusu");
    row.append(node("small", [state[file.state], ...metrics].join(" · ")));
    if (file.error) {
      const error = node("small", file.error);
      error.className = "issue";
      row.append(error);
    }
    const links = node("div", "");
    links.className = "links";
    const primary = file.downloads.includes("rag_markdown") ? "rag_markdown" : "clean_markdown";
    const downloads = [...file.downloads].sort((left, right) => (right === primary) - (left === primary));
    for (const kind of downloads) {
      const link = node("a", labels[kind]);
      if (kind === primary) link.className = "primary-download";
      link.href = "/api/jobs/" + id + "/files/" + index + "/" + kind;
      links.append(link);
    }
    if (links.childElementCount) row.append(links);
    if (file.state === "review") {
      const review = node("a", "İncelemeye git");
      review.href = "#review-panel";
      row.append(review);
    }
    return row;
  });
  list.replaceChildren(...rows);
}
async function poll(id, list) {
  try {
    const response = await fetch("/api/jobs/" + id);
    if (!response.ok) {
      list.replaceChildren(node("li", "İş durumu artık erişilebilir değil."));
      return;
    }
    const {files} = await response.json();
    show(list, files, id);
    if (files.some(file => ["queued","processing"].includes(file.state))) {
      window.setTimeout(() => poll(id, list), 1200);
    }
  } catch {
    window.setTimeout(() => poll(id, list), 3000);
  }
}
form.addEventListener("submit", async event => {
  event.preventDefault();
  feedback.textContent = "";
  const button = form.querySelector('button[type="submit"]');
  const useDrive = source.value === "drive";
  const files = Array.from(input.files);
  const links = [...new Set([...pickedDrive.keys(), ...driveLinks.value.split(/\r?\n/).map(line => line.trim()).filter(Boolean)])];
  const total = files.reduce((sum, file) => sum + file.size, 0);
  if ((useDrive ? links.length : files.length) > 16 || (!useDrive && total > 4 * 1024 * 1024 * 1024)) {
    feedback.textContent = "Bu yüklemeyi daha küçük dosya gruplarına ayırın.";
    return;
  }
  if (useDrive && !links.length) {
    feedback.textContent = "En az bir Drive PDF’si seçin veya dosya bağlantısı girin.";
    return;
  }
  const credential = keyInput.value || null;
  keyInput.value = "";
  button.disabled = true;
  button.textContent = "Yükleniyor…";
  let uploadId;
  const headers = {"X-Pdf2RAG":"upload"};
  try {
    const options = {
      dpi: Number(form.elements.dpi.value),
      batch_pages: Number(form.elements.batch_pages.value),
      refine: document.querySelector("#refine").checked,
    };
    let result;
    if (useDrive) {
      button.textContent = "Drive’dan aktarılıyor…";
      const token = driveToken.value.trim() || googleToken;
      driveToken.value = "";
      result = await send("/api/drive", "POST", {...options, api_key:credential, token, links}, true);
      driveLinks.value = "";
      clearDriveSelection();
    } else {
      const upload = await send("/api/uploads", "POST", {
        ...options, files: files.map(file => ({name:file.name, size:file.size})),
      }, true);
      uploadId = upload.id;
      const path = "/api/uploads/" + upload.id;
      let uploaded = 0;
      for (const [index, file] of files.entries()) {
        for (let offset = 0; offset < file.size; offset += upload.chunk_bytes) {
          const chunk = file.slice(offset, offset + upload.chunk_bytes);
          await send(path + "/files/" + index + "?offset=" + offset, "PUT", chunk);
          uploaded += chunk.size;
          button.textContent = "Yükleniyor · %" + Math.floor(100 * uploaded / total);
        }
      }
      result = await send(path + "/submit", "POST", {api_key:credential}, true);
      uploadId = undefined;
    }
    document.querySelector("#empty").hidden = true;
    const list = node("ol", "");
    list.className = "batch";
    jobs.append(list);
    await poll(result.id, list);
  } catch (error) {
    feedback.textContent = error.message;
    if (uploadId) {
      fetch("/api/uploads/" + uploadId, {method:"DELETE", headers}).catch(() => {});
    }
  } finally {
    button.disabled = false;
    button.textContent = "Kuyruğa ekle";
  }
});
