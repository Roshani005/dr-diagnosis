// Tiny UI helpers (kept minimal on purpose)
(() => {
  const root = document.documentElement;
  const onScroll = () => {
    root.classList.toggle("scrolled", window.scrollY > 8);
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Show a lightweight loading overlay during predictions.
  const ensureOverlay = () => {
    let el = document.getElementById("loading-overlay");
    if (el) return el;
    el = document.createElement("div");
    el.id = "loading-overlay";
    el.className = "loading";
    el.innerHTML = `
      <div class="loading__card" role="status" aria-live="polite">
        <div class="loading__spinner" aria-hidden="true"></div>
        <div class="loading__text">
          <div class="loading__title">Processing…</div>
          <div class="loading__sub">Generating your risk assessment</div>
        </div>
      </div>
    `;
    document.body.appendChild(el);
    return el;
  };

  document.addEventListener(
    "submit",
    (e) => {
      const form = e.target;
      if (!(form instanceof HTMLFormElement)) return;
      if (form.method.toLowerCase() !== "post") return;
      if (form.dataset.loading !== "true") return;
      const overlay = ensureOverlay();
      overlay.classList.add("loading--show");
    },
    true
  );
})();

