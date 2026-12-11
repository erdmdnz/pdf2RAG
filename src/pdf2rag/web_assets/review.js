const reviewUI = {
  doc: document.querySelector("#review-doc"),
  pages: document.querySelector("#review-pages"),
  text: document.querySelector("#review-text"),
  work: document.querySelector("#review-work"),
  status: document.querySelector("#review-notice"),
  images: document.querySelector("#review-images"),
  issues: document.querySelector("#review-issues"),
  versions: document.querySelector("#review-versions"),
  blank: document.querySelector("#review-blank"),
  save: document.querySelector("#review-save"),
  final: document.querySelector("#review-final"),
  clean: document.querySelector("#review-clean"),
  downloads: document.querySelector("#review-downloads"),
  verifiedDownloads: document.querySelector("#review-verified-downloads"),
};
let reviewRevision = 0;
let reviewPages = [];
let activeMilliseconds = 0;
let activeSince = null;
let pageRequest = 0;
function trackReviewTime() {
  const now = performance.now();
  if (activeSince !== null) activeMilliseconds += now - activeSince;
  activeSince = !reviewUI.work.hidden && document.hasFocus() && !document.hidden &&
    location.hash === "#review-panel" ? now : null;
}
document.addEventListener("visibilitychange", trackReviewTime);
window.addEventListener("focus", trackReviewTime);
window.addEventListener("blur", trackReviewTime);
const reviewStates = {pending:"İnceleme bekliyor", unverified:"OCR çıktısı", verified:"Onaylandı"};
const issueLabels = {
  omni_edit:"Nemotron düzeltme önerisi", missing_text:"Eksik metin adayı",
  omni_uncertain:"Nemotron belirsizlik bildirdi", embedded_text_differs:"PDF metin katmanı farklı",
  possible_reading_order_jump:"Okuma sırası kontrolü", selected_page_incomplete:"Sayfa eksik",
  native_text_uncovered:"Eksik metin kapsaması", native_text_region:"Kaynakta kontrol edilecek bölge",
  scan_text_uncovered:"Taramada düşük metin kapsaması", scan_text_region:"Taramada kontrol edilecek bölge",
};
async function reviewRequest(url, method = "GET", body) {
  const response = await fetch(url, {
    method, headers: {"X-Pdf2RAG":"upload", "Content-Type":"application/json"},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw Error(typeof result.detail === "string" ? result.detail : "İşlem başarısız.");
  return result;
}
function option(label, value) {
  const item = node("option", label);
  item.value = value;
  return item;
}
function addIssue(issue) {
  const item = node("details", "");
  item.append(node("summary", issueLabels[issue.code] || issue.code));
  if (issue.detail) item.append(node("p", issue.detail));
  if (issue.original) item.append(node("pre", issue.original));
  if (issue.suggestion) {
    item.append(node("pre", issue.suggestion));
    const use = node("button", "Öneriyi metne al");
    use.type = "button";
    use.addEventListener("click", () => {
      const value = reviewUI.text.value;
      const at = issue.original ? value.indexOf(issue.original) : -1;
      if (at >= 0 && value.indexOf(issue.original, at + issue.original.length) < 0) {
        reviewUI.text.setRangeText(issue.suggestion, at, at + issue.original.length, "select");
      } else if (!issue.original) {
        const position = reviewUI.text.selectionStart;
        reviewUI.text.setRangeText("\n\n" + issue.suggestion + "\n\n", position, position, "select");
      } else {
        reviewUI.status.textContent = "Özgün ifade tek bir yerde bulunamadı. Değişikliği düzenleyicide uygulayın.";
      }
      reviewUI.text.focus();
    });
    item.append(use);
  }
  if (issue.box && reviewUI.images.childElementCount === 1) {
    const highlight = node("button", "Kaynakta göster");
    highlight.type = "button";
    highlight.addEventListener("click", () => {
      const overlay = document.querySelector(".review-box");
      const b = issue.box;
      overlay.style.left = b.x0 * 100 + "%";
      overlay.style.top = b.y0 * 100 + "%";
      overlay.style.width = (b.x1 - b.x0) * 100 + "%";
      overlay.style.height = (b.y1 - b.y0) * 100 + "%";
      overlay.hidden = false;
      overlay.scrollIntoView({block:"nearest"});
    });
    item.append(highlight);
  }
  reviewUI.issues.append(item);
}
async function reviewPage(number) {
  const request = ++pageRequest;
  reviewUI.work.hidden = true;
  trackReviewTime();
  if (!number || !reviewUI.doc.value) return;
  const url = reviewUI.doc.value + "/pages/" + number;
  const page = await reviewRequest(url);
  if (request !== pageRequest || url !== reviewUI.doc.value + "/pages/" + reviewUI.pages.value) return;
  reviewRevision = page.revision;
  reviewUI.text.value = page.text;
  reviewUI.blank.checked = false;
  reviewUI.blank.disabled = !page.image_count;
  reviewUI.versions.replaceChildren();
  for (const entry of page.history) {
    const change = node("details", "");
    change.append(node("summary", "Sürüm " + entry.revision + " · " +
      new Date(entry.changed_at).toLocaleString("tr-TR")));
    if (entry.before_text === entry.after_text) {
      change.append(node("p", entry.confirmed_blank ? "Boş sayfa onayı" : "Metin değiştirilmeden onaylandı."));
    } else {
      change.append(node("strong", "Önce"), node("pre", entry.before_text),
                    node("strong", "Sonra"), node("pre", entry.after_text));
    }
    reviewUI.versions.append(change);
  }
  if (!page.history.length) reviewUI.versions.append(node("p", "Kayıtlı değişiklik yok."));
  reviewUI.images.replaceChildren();
  for (let i = 0; i < page.image_count; i++) {
    const frame = node("div", "");
    frame.className = "review-image";
    const img = document.createElement("img");
    img.src = url + "/images/" + i;
    img.alt = "Kaynak sayfa " + number + (page.image_count > 1 ? " · bölge " + (i + 1) : "");
    const overlay = node("span", "");
    overlay.className = "review-box";
    overlay.hidden = true;
    frame.append(img, overlay);
    reviewUI.images.append(frame);
  }
  if (!page.image_count) reviewUI.images.append(node("p", "Kaynak görüntü yok."));
  reviewUI.issues.replaceChildren();
  page.issues.forEach(addIssue);
  activeMilliseconds = 0;
  reviewUI.work.hidden = false;
  trackReviewTime();
}
async function reviewDocument(preferred) {
  reviewUI.downloads.replaceChildren();
  reviewUI.verifiedDownloads.replaceChildren();
  reviewUI.pages.replaceChildren();
  reviewUI.work.hidden = true;
  reviewUI.final.disabled = true;
  reviewUI.clean.hidden = true;
  if (!reviewUI.doc.value) return;
  const item = await reviewRequest(reviewUI.doc.value);
  reviewUI.clean.hidden = !item.clean_markdown;
  reviewUI.clean.classList.toggle("primary-download", !(item.verified_downloads || []).includes("rag-markdown"));
  reviewUI.clean.href = reviewUI.doc.value + "/clean-markdown";
  const verifiedLabels = {
    "preservation": "Koruma JSON",
    "rag-json": "Kaynaklı RAG JSON",
    "rag-markdown": "Kaynaklı RAG Markdown indir",
  };
  for (const kind of item.verified_downloads || []) {
    const link = document.createElement("a");
    link.href = reviewUI.doc.value + "/verified/" + kind;
    link.textContent = verifiedLabels[kind];
    if (kind === "rag-markdown") link.className = "primary-download";
    reviewUI.verifiedDownloads.append(link);
  }
  reviewPages = item.pages;
  const pending = reviewPages.filter(page => page.status === "pending");
  const coverage = item.pages.length < item.expected_pages
    ? " · " + item.pages.length + "/" + item.expected_pages + " kaynak sayfa işlendi." : "";
  reviewUI.status.textContent = pending.length + " sayfa inceleme bekliyor." + coverage;
  reviewUI.pages.replaceChildren(...reviewPages.map(page => option(
    page.page_number + " · " + reviewStates[page.status], page.page_number,
  )));
  const next = pending.find(page => page.page_number > Number(preferred || 0));
  reviewUI.pages.value = String((next || pending[0] || reviewPages[0])?.page_number || "");
  reviewUI.final.disabled = !!pending.length;
  await reviewPage(reviewUI.pages.value);
}
async function reviewLoad() {
  const previous = reviewUI.doc.value;
  const {documents} = await reviewRequest("/api/review");
  reviewUI.doc.replaceChildren(...documents.map(doc => option(
    doc.name + " · " + doc.pending + " bekleyen", "/api/review/" + doc.document_id + "/" + doc.run_id,
  )));
  if (documents.some(doc => previous.endsWith("/" + doc.run_id))) reviewUI.doc.value = previous;
  if (!documents.length) reviewUI.status.textContent = "Henüz incelenecek belge yok.";
  await reviewDocument();
}
function reviewAction(action) {
  return async () => {
    try { await action(); }
    catch (error) { reviewUI.status.textContent = error.message; }
  };
}
reviewUI.doc.addEventListener("change", reviewAction(() => reviewDocument()));
reviewUI.pages.addEventListener("change", reviewAction(() => reviewPage(reviewUI.pages.value)));
reviewUI.save.addEventListener("click", reviewAction(async () => {
  reviewUI.save.disabled = true;
  try {
    const number = reviewUI.pages.value;
    trackReviewTime();
    await reviewRequest(reviewUI.doc.value + "/pages/" + number, "PUT",
                        {text:reviewUI.text.value, revision:reviewRevision,
                         confirmed_blank:reviewUI.blank.checked,
                         active_seconds:Math.round(activeMilliseconds / 1000)});
    await reviewDocument(number);
  } finally { reviewUI.save.disabled = false; }
}));
reviewUI.final.addEventListener("click", reviewAction(async () => {
  const url = reviewUI.doc.value + "/final";
  const {revision, formats} = await reviewRequest(url, "POST");
  const names = {markdown:"Son Markdown", json:"Son JSON", rag:"RAG JSONL"};
  reviewUI.downloads.replaceChildren(...formats.map(kind => {
    const link = node("a", names[kind]);
    link.href = url + "/" + revision + "/" + kind;
    return link;
  }));
}));
function reviewTab() {
  const active = location.hash === "#review-panel";
  document.querySelector("#upload-panel").hidden = active;
  document.querySelector("#review-panel").hidden = !active;
  trackReviewTime();
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === (active ? "#review-panel" : "#upload-panel")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (active) reviewAction(reviewLoad)();
}
window.addEventListener("hashchange", reviewTab);
reviewTab();
