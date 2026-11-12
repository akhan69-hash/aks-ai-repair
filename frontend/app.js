// app.js
//
// Talks to the live Modal-deployed FastAPI service (see config.js for the
// URL). No mocked data, no localhost fallback -- if API_BASE_URL is wrong
// or the API is down, this shows an error banner instead of pretending to
// work. Same is true of recalls: they come straight from NHTSA's real
// public API on the backend, never invented here.

const PAGE_SIZE = 5; // fixed -- real feedback: "remove choosing number of
                      // results and add pages" instead of a free-choice count.

const form = document.getElementById("search-form");
const queryInput = document.getElementById("query");
const categorySelect = document.getElementById("category");
const makeInput = document.getElementById("make");
const modelInput = document.getElementById("model");
const yearInput = document.getElementById("year");
const submitBtn = document.getElementById("submit-btn");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const errorBanner = document.getElementById("api-error");
const footerEl = document.getElementById("pipeline-footer");
const recallBanner = document.getElementById("recall-banner");
const paginationEl = document.getElementById("pagination");
const pageIndicator = document.getElementById("page-indicator");
const prevPageBtn = document.getElementById("prev-page");
const nextPageBtn = document.getElementById("next-page");
const vehicleSuggestStatus = document.getElementById("vehicle-suggest-status");

// Current page persists across Prev/Next clicks without re-typing the form;
// reset to 1 whenever the actual search terms change (new submit).
let currentPage = 1;

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.hidden = true;
}

function apiUrl(path) {
  if (!API_BASE_URL || API_BASE_URL.includes("REPLACE_WITH_YOUR_MODAL_URL")) {
    throw new Error(
      "config.js still has the placeholder API_BASE_URL -- set it to your deployed Modal URL."
    );
  }
  return API_BASE_URL.replace(/\/$/, "") + path;
}

async function loadPipelineInfo() {
  try {
    const res = await fetch(apiUrl("/pipeline-info"));
    if (res.status === 503) {
      showError("API is up but the pipeline artifact failed to load (503). Check the Modal deployment logs.");
      return;
    }
    if (!res.ok) {
      showError(`Unexpected response from /pipeline-info: HTTP ${res.status}`);
      return;
    }
    const info = await res.json();
    clearError();

    categorySelect.innerHTML = '<option value="">Any category</option>';
    for (const cat of info.categories) {
      const opt = document.createElement("option");
      opt.value = cat;
      opt.textContent = cat;
      categorySelect.appendChild(opt);
    }

    footerEl.hidden = false;
    footerEl.innerHTML = `
      Pipeline: <strong>${info.steps.join(" &rarr; ")}</strong>
      &middot; ${info.n_documents} services &middot; scikit-learn ${info.sklearn_version}
      &middot; built ${new Date(info.built_at).toLocaleString()}
      &middot; <a href="${API_BASE_URL}/docs" target="_blank" rel="noopener">API docs</a>
    `;
  } catch (err) {
    showError(`Could not reach the API at ${API_BASE_URL}: ${err.message}`);
  }
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function renderRecalls(data) {
  // Three real states, all distinguishable: no vehicle given (banner
  // hidden entirely), vehicle given + real NHTSA lookup failed
  // (recalls_error -- an honest failure banner, not silently "no recalls"),
  // and vehicle given + lookup succeeded (0 or more related_recalls).
  if (!data.make) {
    recallBanner.hidden = true;
    return;
  }

  if (data.recalls_error) {
    // Real feedback: a raw exception string ("HTTPStatusError: Client
    // error '400 Bad Request' for url...") was leaking straight to users.
    // The real technical detail still goes to the console for debugging --
    // just not on-screen, where it read as broken rather than "we
    // genuinely couldn't check this time."
    console.warn("Recall lookup failed:", data.recalls_error);
    recallBanner.hidden = false;
    recallBanner.className = "recall-banner recall-banner-warn";
    recallBanner.innerHTML = `⚠️ We couldn't check for recalls on your ${escapeHtml(data.year)} ${escapeHtml(data.make)} ${escapeHtml(data.model)} right now. This doesn't affect the services below -- try again in a moment, or search without the vehicle fields.`;
    return;
  }

  if (data.related_recalls.length === 0) {
    recallBanner.hidden = false;
    recallBanner.className = "recall-banner recall-banner-ok";
    recallBanner.innerHTML = `✅ Checked ${data.total_recalls_checked} real open NHTSA recall(s) for your ${escapeHtml(data.year)} ${escapeHtml(data.make)} ${escapeHtml(data.model)} — none look related to what you described.`;
    return;
  }

  recallBanner.hidden = false;
  recallBanner.className = "recall-banner recall-banner-alert";
  const items = data.related_recalls.map(r => `
    <div class="recall-item">
      <div class="recall-item-top">
        <strong>${escapeHtml(r.component)}</strong>
        <span class="recall-campaign">NHTSA #${escapeHtml(r.campaign_number)}</span>
      </div>
      <p>${escapeHtml(r.summary)}</p>
      <p class="recall-consequence"><strong>Risk:</strong> ${escapeHtml(r.consequence)}</p>
      <p class="recall-remedy"><strong>Remedy:</strong> ${escapeHtml(r.remedy)}</p>
    </div>
  `).join("");
  recallBanner.innerHTML = `
    <div class="recall-heading">🚨 This may match a real, official recall on your ${escapeHtml(data.year)} ${escapeHtml(data.make)} ${escapeHtml(data.model)}</div>
    ${items}
  `;
}

function renderResults(data) {
  resultsEl.innerHTML = "";
  if (data.results.length === 0) {
    statusEl.hidden = false;
    statusEl.textContent = "No matching services found.";
    paginationEl.hidden = true;
    return;
  }
  statusEl.hidden = true;

  for (const r of data.results) {
    const li = document.createElement("li");
    li.className = "result-card";
    // Real feedback: "make the description of service expandable" --
    // clamped to 2 lines by default (some catalog descriptions run 2-3
    // sentences) with a real toggle, rather than always showing the full
    // text or always truncating it.
    // Real feedback (2026-09-16): "remove match score" -- customers don't
    // need the internal TF-IDF similarity number, just the ranked results.
    li.innerHTML = `
      <div class="result-top">
        <span class="result-name">${escapeHtml(r.name)}</span>
        <span class="result-category">${escapeHtml(r.category)}</span>
      </div>
      <p class="result-desc result-desc-clamped">${escapeHtml(r.description)}</p>
      <button type="button" class="desc-toggle">Read more</button>
      <div class="result-meta">
        <span><strong>$${r.price_low}&ndash;$${r.price_high}</strong></span>
        <span><strong>${r.duration_minutes} min</strong></span>
      </div>
    `;
    resultsEl.appendChild(li);
  }

  // Only bother showing a toggle for descriptions that actually overflow 2
  // lines -- a short description with a "Read more" button that expands to
  // reveal nothing new is a real, if minor, UX bug.
  for (const desc of resultsEl.querySelectorAll(".result-desc-clamped")) {
    const toggle = desc.nextElementSibling;
    if (desc.scrollHeight <= desc.clientHeight + 1) {
      toggle.hidden = true;
    }
  }

  // Real pagination over the full ranked list (see PAGE_SIZE above) --
  // replaces the old free-choice "# of results" input.
  paginationEl.hidden = false;
  pageIndicator.textContent = `Page ${data.page} of ${data.total_pages} (${data.total_results} total matches)`;
  prevPageBtn.disabled = data.page <= 1;
  nextPageBtn.disabled = data.page >= data.total_pages;
}

// One delegated listener (not one per card, since cards are wiped and
// re-rendered on every search/page change) toggles a description between
// clamped and fully expanded.
resultsEl.addEventListener("click", (e) => {
  if (!e.target.classList.contains("desc-toggle")) return;
  const desc = e.target.previousElementSibling;
  const expanded = desc.classList.toggle("result-desc-expanded");
  desc.classList.toggle("result-desc-clamped", !expanded);
  e.target.textContent = expanded ? "Show less" : "Read more";
});

function buildPayload() {
  const payload = {
    query: queryInput.value,
    page: currentPage,
    page_size: PAGE_SIZE,
  };
  if (categorySelect.value) {
    payload.category = categorySelect.value;
  }
  // All-or-nothing on the backend -- only send vehicle fields when all
  // three are actually filled in, so a half-filled vehicle doesn't turn
  // into a confusing 422 from a field the user never meant to submit.
  const make = makeInput.value.trim();
  const model = modelInput.value.trim();
  const year = yearInput.value.trim();
  if (make && model && year) {
    payload.make = make;
    payload.model = model;
    payload.year = Number(year);
  }
  return payload;
}

// Real feedback: a raw Pydantic validation array ("[{"type":
// "string_too_short",...}]") was showing up as-is on screen -- turns the
// small set of validation errors this API can actually produce into plain
// English. Falls back to the raw detail (still not a stack trace) for
// anything genuinely unanticipated, rather than silently swallowing it.
function friendlyValidationMessage(detail) {
  if (!Array.isArray(detail)) return String(detail);
  const messages = detail.map((err) => {
    const field = Array.isArray(err.loc) ? err.loc[err.loc.length - 1] : "input";
    if (field === "query" && err.type === "string_too_short") {
      return "Please describe what's going on with your car before searching.";
    }
    if (field === "page_size" || field === "page") {
      return `${field === "page_size" ? "Results per page" : "Page"} must be a valid number in range.`;
    }
    if (field === "category") {
      return "That's not a real service category -- pick one from the dropdown.";
    }
    if (field === "year") {
      return "Please enter a real 4-digit model year.";
    }
    if (String(err.msg || "").includes("make, model, and year must all be")) {
      return "Please fill in Make, Model, and Year together (or leave all three blank).";
    }
    return err.msg || "That input isn't valid.";
  });
  return [...new Set(messages)].join(" ");
}

async function runSearch() {
  clearError();

  // Client-side guard: a blank query can reach here via Prev/Next or a
  // quick-tile click, which bypass the search <form>'s own native "required"
  // validation (that only fires on a real form submit). Catching it here
  // means the user sees a plain, friendly nudge instead of a real round
  // trip to the API just to get told the same thing back as a 422.
  if (!queryInput.value.trim()) {
    statusEl.hidden = false;
    statusEl.textContent = "Please describe what's going on with your car before searching.";
    queryInput.focus();
    return;
  }

  statusEl.hidden = false;
  statusEl.textContent = "Searching...";
  submitBtn.disabled = true;

  const payload = buildPayload();

  try {
    const res = await fetch(apiUrl("/search"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (res.status === 422) {
      const body = await res.json();
      console.warn("Search validation error:", body.detail);
      statusEl.hidden = false;
      statusEl.textContent = friendlyValidationMessage(body.detail);
      recallBanner.hidden = true;
      paginationEl.hidden = true;
      return;
    }
    if (res.status === 503) {
      const body = await res.json();
      showError(`API unavailable (503): ${body.detail}`);
      statusEl.hidden = true;
      return;
    }
    if (!res.ok) {
      statusEl.hidden = false;
      statusEl.textContent = `Unexpected error: HTTP ${res.status}`;
      return;
    }

    const data = await res.json();
    statusEl.hidden = true;
    renderResults(data);
    renderRecalls(data);
  } catch (err) {
    showError(`Could not reach the API at ${API_BASE_URL}: ${err.message}`);
    statusEl.hidden = true;
  } finally {
    submitBtn.disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  currentPage = 1; // a new search always starts back on page 1
  resultsEl.innerHTML = "";
  runSearch();
});

// Real feedback: "enter should work after describing issue." A <textarea>
// doesn't auto-submit its form on Enter the way a single-line <input>
// does -- Shift+Enter still inserts a newline (for a genuinely multi-line
// description), plain Enter submits.
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

prevPageBtn.addEventListener("click", () => {
  if (currentPage > 1) {
    currentPage -= 1;
    runSearch();
  }
});

nextPageBtn.addEventListener("click", () => {
  currentPage += 1;
  runSearch();
});

// ---------------------------------------------------------------------------
// Live shop queue sidebar -- real feedback: "Make the wait on the left side
// of the screen, wth customer name, car type and time till finish... like a
// side panel." Always visible now (no click-to-expand). Only WAITING and
// IN_PROGRESS entries are shown -- "do not make it very big," and a
// completed job isn't part of "the wait." The long synthetic-data
// disclaimer is deliberately NOT rendered here per real feedback ("do not
// need these here, i can add these details in the report") -- it's still
// in the real API response (data.note) for anyone building on this later,
// just not shown in this UI.
// ---------------------------------------------------------------------------

const queueBody = document.getElementById("queue-body");

async function loadQueue() {
  try {
    const res = await fetch(apiUrl("/queue"));
    if (!res.ok) {
      queueBody.innerHTML = `<p class="queue-empty">Couldn't load the queue (HTTP ${res.status}).</p>`;
      return;
    }
    const data = await res.json();
    const statusOrder = { ready_for_pickup: 0, in_progress: 1, waiting: 2 };
    const active = data.entries
      .filter(e => e.status in statusOrder)
      .sort((a, b) => statusOrder[a.status] - statusOrder[b.status]);
    if (active.length === 0) {
      queueBody.innerHTML = `<p class="queue-empty">No cars currently in the queue.</p>`;
      return;
    }
    queueBody.innerHTML = active.map(e => {
      const timeText = e.status === "ready_for_pickup"
        ? `✅ Ready for pickup!`
        : e.status === "in_progress"
        ? `🔧 ~${e.remaining_minutes} min left`
        : `⏳ #${e.position_in_line} in line · ~${e.estimated_wait_minutes} min wait`;
      return `
        <div class="queue-row status-row-${e.status}">
          <div class="queue-row-name">${escapeHtml(e.customer_name)}</div>
          <div class="queue-row-car">${escapeHtml(e.year)} ${escapeHtml(e.make)} ${escapeHtml(e.model)}</div>
          <div class="queue-row-time status-${e.status}">${timeText}</div>
        </div>
      `;
    }).join("");
  } catch (err) {
    queueBody.innerHTML = `<p class="queue-empty">Couldn't reach the API: ${escapeHtml(err.message)}</p>`;
  }
}

loadQueue();

// ---------------------------------------------------------------------------
// Suggestive make/model search -- real feedback: "make the make and model
// and year suggestive search... Drop downs are scrollable. Make it
// suggestions once the user starts typing." Real NHTSA vehicle data
// (proxied through the backend -- vPIC has no CORS support for a direct
// browser call), not an invented/hardcoded list.
//
// A custom dropdown, not the browser's native <datalist> -- real feedback
// found datalist wasn't good enough here: its native popup isn't reliably
// scrollable across browsers, its open/close timing isn't scriptable (it
// pops up on focus even with an empty field), and it can't be styled to
// match the theme. This is a small, dependency-free implementation instead.
// ---------------------------------------------------------------------------

function debounce(fn, delayMs) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}

/** Wires one text input to one <ul> suggestion menu. `getSuggestions(value)`
 * returns an array (or Promise of one) of real strings to offer once the
 * field has real typed content, scrollable via CSS (see .autocomplete-menu),
 * dismissible by Escape or a click outside, and navigable with Up/Down/Enter
 * like a real dropdown.
 *
 * Optional `getDefaultSuggestions()` -- real feedback: "After entering the
 * car make, show the most owned models first... as soon as user starts
 * typing start going back to suggestions same as make." When provided, it's
 * shown instead of an empty/hidden menu whenever the field is focused (or
 * cleared back to empty) with no typed text yet; typing anything at all
 * immediately falls through to the normal filtered `getSuggestions` path,
 * same as every other autocomplete field. */
function attachAutocomplete(input, menu, getSuggestions, getDefaultSuggestions) {
  let activeIndex = -1;

  function render(items) {
    menu.innerHTML = "";
    activeIndex = -1;
    if (items.length === 0) {
      menu.hidden = true;
      return;
    }
    for (const item of items) {
      const li = document.createElement("li");
      li.className = "autocomplete-item";
      li.textContent = item;
      li.addEventListener("mousedown", (e) => {
        // mousedown (not click) fires BEFORE the input's blur -- otherwise
        // blur would close the menu first and the click would land on
        // nothing.
        e.preventDefault();
        input.value = item;
        menu.hidden = true;
        input.dispatchEvent(new Event("input", { bubbles: true }));
      });
      menu.appendChild(li);
    }
    menu.hidden = false;
  }

  function setActive(index) {
    const items = [...menu.children];
    items.forEach(el => el.classList.remove("active"));
    if (index >= 0 && index < items.length) {
      items[index].classList.add("active");
      items[index].scrollIntoView({ block: "nearest" });
    }
    activeIndex = index;
  }

  async function showDefault() {
    if (input.value.trim() || !getDefaultSuggestions) return;
    render(await getDefaultSuggestions());
  }

  const onType = debounce(async () => {
    const value = input.value.trim();
    if (!value) {
      if (getDefaultSuggestions) {
        render(await getDefaultSuggestions());
      } else {
        menu.hidden = true;
      }
      return;
    }
    const result = await getSuggestions(value);
    render(result);
  }, 150);

  input.addEventListener("input", onType);
  input.addEventListener("focus", showDefault);

  input.addEventListener("keydown", (e) => {
    if (menu.hidden) return;
    const count = menu.children.length;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((activeIndex + 1) % count);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((activeIndex - 1 + count) % count);
    } else if (e.key === "Enter" && activeIndex >= 0) {
      e.preventDefault();
      menu.children[activeIndex].dispatchEvent(new Event("mousedown"));
    } else if (e.key === "Escape") {
      menu.hidden = true;
    }
  });

  input.addEventListener("blur", () => {
    // Delayed so a suggestion's own mousedown handler (above) still fires
    // first if that's what triggered this blur.
    setTimeout(() => { menu.hidden = true; }, 100);
  });
}

let allMakesCache = null; // the real ~195-make list, fetched once and filtered client-side as the user types

async function loadAllMakes() {
  try {
    const res = await fetch(apiUrl("/vehicle-makes"));
    if (!res.ok) return;
    const data = await res.json();
    allMakesCache = data.makes;
  } catch {
    // Suggestive search is a convenience, not a requirement -- a failed
    // fetch here just means the Make field falls back to a plain text
    // input (still fully usable), not an error banner over the whole page.
  }
}

attachAutocomplete(makeInput, document.getElementById("make-menu"), (value) => {
  if (!allMakesCache) return [];
  const needle = value.toLowerCase();
  return allMakesCache.filter(m => m.toLowerCase().includes(needle)).slice(0, 30);
});

let modelsCacheKey = null;
let modelsCache = [];

// Real feedback: "After entering the car make, show the most owned models
// first maybe 3/4 of them." NHTSA's vPIC API (the real data source for
// makes/models here) has no ownership or sales-volume data at all -- there
// is no genuine "most owned" signal to query for any make. Rather than
// fabricate one, this is a small curated list of real, publicly known
// best-selling models for the handful of high-volume US makes a shop would
// most often see, used only as a starting point before the user types
// anything. It's cross-checked against the real NHTSA model list for that
// make/year below, so it can only ever suggest models that actually exist
// -- never an invented one. Any make not in this list simply shows the
// first few real NHTSA-returned models instead, with no popularity claim.
const POPULAR_MODELS_BY_MAKE = {
  toyota: ["Camry", "Corolla", "RAV4", "Highlander"],
  honda: ["Civic", "Accord", "CR-V", "Pilot"],
  ford: ["F-150", "Explorer", "Escape", "Mustang"],
  chevrolet: ["Silverado", "Equinox", "Malibu", "Tahoe"],
  nissan: ["Altima", "Rogue", "Sentra", "Pathfinder"],
  jeep: ["Wrangler", "Grand Cherokee", "Cherokee", "Compass"],
  hyundai: ["Elantra", "Tucson", "Santa Fe", "Sonata"],
  kia: ["Sorento", "Forte", "Sportage", "Optima"],
  subaru: ["Outback", "Forester", "Crosstrek", "Impreza"],
  volkswagen: ["Jetta", "Tiguan", "Passat", "Atlas"],
  bmw: ["3 Series", "5 Series", "X5", "X3"],
  "mercedes-benz": ["C-Class", "E-Class", "GLC", "GLE"],
  gmc: ["Sierra", "Terrain", "Acadia", "Yukon"],
  ram: ["1500", "2500", "3500"],
  dodge: ["Charger", "Challenger", "Durango"],
  mazda: ["CX-5", "Mazda3", "CX-9", "CX-30"],
  audi: ["A4", "Q5", "A6", "Q7"],
  lexus: ["RX", "ES", "NX", "GX"],
};

/** Fetches (and caches) the real NHTSA model list for the current
 * make+year, then returns it filtered to `value` -- an empty `value`
 * returns the full real list, which the default-suggestions helper below
 * relies on to build its curated/fallback shortlist. */
async function getModelSuggestions(value) {
  const make = makeInput.value.trim();
  if (!make) return [];
  // Real models genuinely depend on year (NHTSA's own list changes year to
  // year) -- default to the current year until the user fills theirs in,
  // so suggestions are still useful before Year is typed.
  const year = Number(yearInput.value) || new Date().getFullYear();
  const cacheKey = `${make.toLowerCase()}|${year}`;
  if (cacheKey !== modelsCacheKey) {
    vehicleSuggestStatus.hidden = false;
    vehicleSuggestStatus.textContent = `Looking up real ${year} ${make} models...`;
    try {
      const res = await fetch(apiUrl(`/vehicle-models?make=${encodeURIComponent(make)}&year=${year}`));
      if (!res.ok) {
        vehicleSuggestStatus.textContent = "Couldn't look up models for that make/year -- you can still type one in.";
        return [];
      }
      const data = await res.json();
      modelsCache = data.models;
      modelsCacheKey = cacheKey;
      vehicleSuggestStatus.hidden = modelsCache.length > 0;
      if (modelsCache.length === 0) {
        vehicleSuggestStatus.textContent = `No real ${year} ${make} models found -- you can still type one in.`;
        vehicleSuggestStatus.hidden = false;
      }
    } catch {
      vehicleSuggestStatus.hidden = true;
      return [];
    }
  }
  const needle = value.toLowerCase();
  return modelsCache.filter(m => m.toLowerCase().includes(needle));
}

async function getDefaultModelSuggestions() {
  const make = makeInput.value.trim();
  if (!make) return [];
  const fullList = await getModelSuggestions("");
  if (fullList.length === 0) return [];
  const popular = POPULAR_MODELS_BY_MAKE[make.toLowerCase()];
  if (popular) {
    const realSet = new Set(fullList.map(m => m.toLowerCase()));
    const matched = popular.filter(m => realSet.has(m.toLowerCase()));
    if (matched.length > 0) return matched.slice(0, 4);
  }
  return fullList.slice(0, 4);
}

attachAutocomplete(
  modelInput,
  document.getElementById("model-menu"),
  getModelSuggestions,
  getDefaultModelSuggestions,
);

// Typing a new make/year invalidates the cached model list so the next
// Model keystroke re-fetches instead of filtering stale suggestions.
makeInput.addEventListener("input", () => { modelsCacheKey = null; });
yearInput.addEventListener("input", () => { modelsCacheKey = null; });

loadAllMakes();
loadPipelineInfo();

// ---------------------------------------------------------------------------
// Hero quick-service tiles -- real feedback: "engine oil change service,
// tire rotation, free estimates, and regular car services sit on the
// screen to click." Each maps to a real query against the real catalog
// (or, for Free Estimate -- not itself a catalog service -- to what this
// app already genuinely provides: every search result already comes with
// a real price range, which IS a free estimate, no separate feature to
// fake here).
// ---------------------------------------------------------------------------

const QUICK_TILE_QUERIES = {
  "oil-change": "oil change",
  "tire-rotation": "tire rotation",
  "regular-service": "routine multi-point maintenance inspection",
};

document.querySelectorAll(".quick-tile").forEach((tile) => {
  tile.addEventListener("click", () => {
    const kind = tile.dataset.quick;
    if (kind === "free-estimate") {
      queryInput.scrollIntoView({ behavior: "smooth", block: "center" });
      queryInput.focus();
      queryInput.placeholder = "Describe your issue for a free, real price-range estimate -- e.g. \"brakes squeaking\"";
      return;
    }
    queryInput.value = QUICK_TILE_QUERIES[kind] ?? "";
    currentPage = 1;
    form.scrollIntoView({ behavior: "smooth", block: "start" });
    runSearch();
  });
});
