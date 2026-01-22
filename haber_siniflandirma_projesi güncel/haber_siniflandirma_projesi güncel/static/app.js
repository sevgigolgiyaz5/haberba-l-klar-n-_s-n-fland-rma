const $ = (id) => document.getElementById(id);

const CATEGORY_LABELS_TR = {
  siyaset: "Siyaset",
  dunya: "Dünya",
  ekonomi: "Ekonomi",
  kultur: "Kültür",
  saglik: "Sağlık",
  spor: "Spor",
  teknoloji: "Teknoloji",
};

const CATEGORY_COLORS = {
  siyaset: "#7c3aed",
  dunya: "#0ea5e9",
  ekonomi: "#f59e0b",
  kultur: "#ec4899",
  saglik: "#22c55e",
  spor: "#ef4444",
  teknoloji: "#14b8a6",
};

function setStatus(type, text) {
  const status = $("status");
  status.className = `status status--${type}`;
  status.textContent = text;
}

function setBadge(labelKey) {
  const badge = $("badge");
  const label = CATEGORY_LABELS_TR[labelKey] || labelKey || "-";
  const color = CATEGORY_COLORS[labelKey] || "#334155";
  badge.textContent = label;
  badge.style.background = color;
}

function setConfidence(p) {
  const pct = Math.max(0, Math.min(1, Number(p || 0)));
  $("confFill").style.width = `${Math.round(pct * 100)}%`;
  $("confText").textContent = `${(pct * 100).toFixed(2)}%`;
}

function renderProbabilities(items) {
  const probs = $("probs");
  probs.innerHTML = "";
  if (!Array.isArray(items) || items.length === 0) {
    probs.innerHTML = `<div class="muted">Olasılık bilgisi yok.</div>`;
    return;
  }
  for (const it of items) {
    const key = it.label;
    const p = Number(it.prob || 0);
    const color = CATEGORY_COLORS[key] || "#334155";
    const label = CATEGORY_LABELS_TR[key] || key;

    const row = document.createElement("div");
    row.className = "prob";
    row.innerHTML = `
      <div class="prob__left">
        <span class="swatch" style="background:${color}"></span>
        <span style="font-weight:700">${label}</span>
      </div>
      <div class="prob__val">${(p * 100).toFixed(2)}%</div>
    `;
    probs.appendChild(row);
  }
}

async function predict() {
  const title = $("title").value.trim();
  if (!title) {
    setStatus("error", "Lütfen bir başlık gir.");
    $("result").classList.add("hidden");
    return;
  }

  setStatus("info", "Tahmin yapılıyor...");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });
    const data = await res.json();

    if (!res.ok || data.error) {
      setStatus("error", data.error || "Beklenmeyen hata");
      $("result").classList.add("hidden");
      return;
    }

    $("result").classList.remove("hidden");
    setStatus("info", "Tamam.");

    setBadge(data.prediction);
    $("processed").textContent = data.processed || "";

    const probs = data.probabilities || [];
    renderProbabilities(probs);
    const top = probs.length ? probs[0].prob : 0;
    setConfidence(top);
  } catch (e) {
    setStatus("error", `Bağlantı hatası: ${String(e)}`);
    $("result").classList.add("hidden");
  }
}

function demo() {
  if ($("title").value.trim()) return;
  $("title").value = "Mars'ta su izlerine rastlandı: yeni keşif heyecan yarattı";
}

function clearAll() {
  $("title").value = "";
  $("result").classList.add("hidden");
  setStatus("info", "Başlık girip “Tahmin Et”e bas.");
}

window.addEventListener("DOMContentLoaded", () => {
  $("predict").addEventListener("click", predict);
  $("demo").addEventListener("click", () => {
    demo();
    predict();
  });
  $("clear").addEventListener("click", clearAll);
  $("title").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") predict();
  });
});


