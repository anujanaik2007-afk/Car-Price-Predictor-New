const form = document.getElementById("form");
const submitBtn = document.getElementById("submit");
const errorBox = document.getElementById("error");
const stickerBody = document.getElementById("sticker-body");

const money = (n) =>
  CURRENCY + new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 0 }).format(n);

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function showResult(r, input) {
  const span = Math.max(r.high - r.low, 1);
  const pos = Math.min(100, Math.max(0, ((r.estimate - r.low) / span) * 100));

  stickerBody.innerHTML = `
    <p class="price">${money(r.estimate)}</p>
    <p class="summary">${input.year} ${input.brand}, ${Number(input.km_driven).toLocaleString(LOCALE)} km, ${input.fuel.toLowerCase()}, ${input.transmission.toLowerCase()}</p>
    <div class="range-label"><span>${money(r.low)}</span><span>${money(r.high)}</span></div>
    <div class="range-track" role="img" aria-label="Estimate sits between ${money(r.low)} and ${money(r.high)}">
      <span class="range-marker" style="left:${pos}%"></span>
    </div>
    <p class="range-note">Most similar cars sell inside this range.</p>
  `;

  // replay the print animation
  stickerBody.classList.remove("printing");
  void stickerBody.offsetWidth;
  stickerBody.classList.add("printing");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;

  const data = Object.fromEntries(new FormData(form));
  if (!data.brand || !data.year || data.km_driven === "") {
    showError("Choose a brand and fill in the year and kilometres driven.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Estimating…";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const body = await res.json();
    if (!res.ok) {
      showError(body.error || "Something went wrong. Try again.");
    } else {
      showResult(body, data);
    }
  } catch (err) {
    showError("Could not reach the server. Check that the app is running.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Get estimate";
  }
});
