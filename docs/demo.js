/* Interactive tide map. No libraries. Data: demo_data.js, written by 09_make_demo.py. */
(function () {
  "use strict";
  const D = window.TIDE_DEMO, $ = id => document.getElementById(id);
  if (!D) { $("rtitle").textContent = "demo_data.js is missing: run python 09_make_demo.py"; return; }

  const NY = D.lat.length, NX = D.lon.length, N = D.rows.length, T = D.hours, CELLS = NY * NX;
  const DLON = (D.lon[NX - 1] - D.lon[0]) / (NX - 1), DLAT = (D.lat[NY - 1] - D.lat[0]) / (NY - 1);
  const MX = 111320 * Math.cos((D.lat[0] + D.lat[NY - 1]) / 2 * Math.PI / 180) * DLON, MY = 111320 * DLAT;  // cell size, m
  const VMAX = 3.5, KNOT = 1.94384;
  const gx = lon => (lon - D.lon[0]) / DLON, gy = lat => (lat - D.lat[0]) / DLAT;   // cell centres are whole numbers
  const sea = new Uint8Array(CELLS);
  for (let k = 0; k < N; k++) sea[D.rows[k] * NX + D.cols[k]] = 1;

  /* ---------- data ---------- */
  // Land cells borrow from their neighbours (display only), so colours reach the true coast.
  const borrow = [];
  {
    const known = Uint8Array.from(sea);
    for (let left = CELLS - N; left > 0;) {
      const ring = [];
      for (let g = 0; g < CELLS; g++) {
        if (known[g]) continue;
        const r = (g / NX) | 0, c = g % NX, from = [];
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
          const q = (r + a) * NX + c + b;
          if (r + a >= 0 && r + a < NY && c + b >= 0 && c + b < NX && known[q]) from.push(q);
        }
        if (from.length) ring.push([g, from]);
      }
      if (!ring.length) break;
      for (const [g] of ring) known[g] = 1;
      borrow.push(...ring);
      left -= ring.length;
    }
  }
  function unpack(b64) {
    const bin = atob(b64), frames = [];
    for (let f = 0; f < T; f++) {
      const u = new Float32Array(CELLS), v = new Float32Array(CELLS);
      for (let k = 0; k < N; k++) {
        const g = D.rows[k] * NX + D.cols[k], o = (f * N + k) * 2;
        u[g] = ((bin.charCodeAt(o) << 24) >> 24) * D.step;
        v[g] = ((bin.charCodeAt(o + 1) << 24) >> 24) * D.step;
      }
      for (const [g, from] of borrow) for (const a of [u, v]) a[g] = from.reduce((s, q) => s + a[q], 0) / from.length;
      frames.push([u, v]);
    }
    return frames;
  }
  const fields = {};
  for (const k in D.fields) fields[k] = unpack(D.fields[k]);
  for (const k in D.layouts) {
    const a = fields[k + "/pinn"], b = fields[k + "/classical"];
    fields[k + "/mean"] = a.map((f, i) => f.map((arr, j) => arr.map((x, g) => (x + b[i][j][g]) / 2)));
  }

  /* ---------- state and controls ---------- */
  const METHODS = { pinn: "Neural network", classical: "Grid solver", mean: "Average of both" };
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let method = "pinn", layout = Object.keys(D.layouts)[0], t = 4, playing = !still, probe = null;

  function choices(id, options, current, pick) {
    for (const [value, label] of options) {
      const l = document.createElement("label");
      l.innerHTML = `<input type="radio" name="${id}" value="${value}"${value === current ? " checked" : ""}><span>${label}</span>`;
      l.firstChild.addEventListener("change", () => { pick(value); restart(maps[1]); refresh(); });
      $(id).append(l);
    }
  }
  choices("method", Object.entries(METHODS), method, v => { method = v; });
  choices("layout", Object.entries(D.layouts).map(([k, l]) => [k, l.label]), layout, v => { layout = v; });

  /* ---------- colour ---------- */
  const STOPS = [[0, 243, 249, 251], [0.12, 211, 231, 240], [0.3, 152, 197, 221], [0.52, 79, 149, 192], [0.76, 31, 99, 154], [1, 12, 53, 96]];
  const LUT = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255, k = Math.max(1, STOPS.findIndex(s => s[0] >= x)), a = STOPS[k - 1], b = STOPS[k], w = (x - a[0]) / (b[0] - a[0]);
    for (let j = 0; j < 3; j++) LUT[i * 3 + j] = a[j + 1] + w * (b[j + 1] - a[j + 1]);
  }
  $("ramp").style.background = `linear-gradient(90deg,${STOPS.map(s => `rgb(${s.slice(1)}) ${s[0] * 100}%`)})`;

  /* ---------- smooth shading: Catmull-Rom between the 1.5 km squares ---------- */
  const K = 4, SX = NX * K, SY = NY * K;
  function taps(n) {
    const idx = [], wt = [];
    for (let i = 0; i < n * K; i++) {
      const p = (i + 0.5) / K - 0.5, b = Math.floor(p), f = p - b;
      idx.push([-1, 0, 1, 2].map(o => Math.min(n - 1, Math.max(0, b + o))));
      wt.push([(-f + 2 * f * f - f * f * f) / 2, (2 - 5 * f * f + 3 * f * f * f) / 2, (f + 4 * f * f - 3 * f * f * f) / 2, (f * f * f - f * f) / 2]);
    }
    return [idx, wt];
  }
  const [IX, WX] = taps(NX), [IY, WY] = taps(NY), half = new Float32Array(NY * SX);
  function upsample(src, out) {
    for (let r = 0; r < NY; r++) for (let x = 0; x < SX; x++) {
      const i = IX[x], w = WX[x], o = r * NX;
      half[r * SX + x] = src[o + i[0]] * w[0] + src[o + i[1]] * w[1] + src[o + i[2]] * w[2] + src[o + i[3]] * w[3];
    }
    for (let y = 0; y < SY; y++) {
      const i = IY[y], w = WY[y], a = i[0] * SX, b = i[1] * SX, c = i[2] * SX, d = i[3] * SX, o = y * SX;
      for (let x = 0; x < SX; x++) out[o + x] = half[a + x] * w[0] + half[b + x] * w[1] + half[c + x] * w[2] + half[d + x] * w[3];
    }
  }

  /* ---------- maps ---------- */
  const maps = ["left", "right"].map((id, i) => {
    const stage = $(id);
    stage.style.aspectRatio = `${NX * MX} / ${NY * MY}`;
    const [base, trails, top] = [0, 1, 2].map(() => stage.appendChild(document.createElement("canvas")).getContext("2d"));
    const small = document.createElement("canvas");
    small.width = SX; small.height = SY;
    const sctx = small.getContext("2d");
    return { stage, base, trails, top, small, sctx, img: sctx.createImageData(SX, SY), parts: [],
             u: new Float32Array(CELLS), v: new Float32Array(CELLS), bu: new Float32Array(SX * SY), bv: new Float32Array(SX * SY),
             key: () => i ? `${layout}/${method}` : "truth" };
  });
  let W = 0, H = 0, dpr = 1;
  const px = x => (x + 0.5) / NX * W, py = y => (NY - 0.5 - y) / NY * H;

  function blend(m) {                                   // the flow at time t, between two hours
    const f = fields[m.key()], i = Math.min(Math.floor(t), T - 2), w = t - i;
    for (const [out, j] of [[m.u, 0], [m.v, 1]]) for (let g = 0; g < CELLS; g++) out[g] = f[i][j][g] + w * (f[i + 1][j][g] - f[i][j][g]);
  }
  function shade(m) {
    upsample(m.u, m.bu); upsample(m.v, m.bv);
    const d = m.img.data;
    for (let y = 0; y < SY; y++) for (let x = 0; x < SX; x++) {
      const s = y * SX + x, o = ((SY - 1 - y) * SX + x) * 4;
      const c = Math.min(255, Math.sqrt(m.bu[s] * m.bu[s] + m.bv[s] * m.bv[s]) / VMAX * 255 | 0) * 3;
      d[o] = LUT[c]; d[o + 1] = LUT[c + 1]; d[o + 2] = LUT[c + 2]; d[o + 3] = 255;
    }
    m.sctx.putImageData(m.img, 0, 0);
    m.base.imageSmoothingQuality = "high";
    m.base.drawImage(m.small, 0, 0, W, H);
  }

  const landMask = new Uint8Array(SX * SY);
  function traceLand(sx, sy) {
    const p = new Path2D();
    for (const ring of D.coast) {
      ring.forEach(([lo, la], i) => p[i ? "lineTo" : "moveTo"]((gx(lo) + 0.5) / NX * sx, (NY - 0.5 - gy(la)) / NY * sy));
      p.closePath();
    }
    return p;
  }
  {
    const c = document.createElement("canvas");
    c.width = SX; c.height = SY;
    const x = c.getContext("2d");
    x.fill(traceLand(SX, SY));
    const a = x.getImageData(0, 0, SX, SY).data;
    for (let i = 0; i < SX * SY; i++) landMask[i] = a[i * 4 + 3] > 127 ? 1 : 0;
  }
  const onLand = (x, y) => landMask[Math.min(SY - 1, Math.max(0, ((NY - 0.5 - y) * K) | 0)) * SX + Math.min(SX - 1, Math.max(0, ((x + 0.5) * K) | 0))];

  const ISLANDS = [["Guernsey", -2.592, 49.449, "center"], ["Herm", -2.436, 49.483, "left"], ["Sark", -2.334, 49.402, "left"],
                   ["Alderney", -2.2, 49.678, "center"], ["Jersey", -2.115, 49.222, "center"]];
  const mark = i => String.fromCharCode(65 + i);
  function overlay(m) {
    const c = m.top, s = dpr;
    c.clearRect(0, 0, W, H);
    const land = traceLand(W, H);
    c.fillStyle = "#e9d8a6"; c.fill(land);
    c.strokeStyle = "#4a4231"; c.lineWidth = 0.9 * s; c.lineJoin = "round"; c.stroke(land);
    const label = (text, x, y, font, colour) => {
      c.font = font; c.lineWidth = 3.5 * s; c.strokeStyle = "rgba(255,255,255,.88)"; c.strokeText(text, x, y);
      c.fillStyle = colour; c.fillText(text, x, y);
    };
    c.textBaseline = "middle";
    for (const [name, lo, la, align] of ISLANDS) {
      c.textAlign = align;
      const x = px(gx(lo)), y = py(gy(la));
      const inland = name === "Guernsey" || name === "Jersey";
      c.font = `600 ${(W / dpr < 480 ? 11.5 : 12.5) * s}px "Libre Franklin", Arial, sans-serif`;
      if (inland) { c.fillStyle = "#13263a"; c.fillText(name, x, y); } else label(name, x, y, c.font, "#13263a");
    }
    for (const [la, lo] of D.layouts[layout].gauges) {
      c.beginPath(); c.arc(px(gx(lo)), py(gy(la)), 5 * s, 0, 7);
      c.fillStyle = "#a8246e"; c.fill(); c.lineWidth = 2 * s; c.strokeStyle = "#fff"; c.stroke();
    }
    D.sites.forEach(([, la, lo], i) => {
      const x = px(gx(lo)), y = py(gy(la)), r = 9.5 * s;
      c.beginPath(); c.moveTo(x, y - r); c.lineTo(x + r, y); c.lineTo(x, y + r); c.lineTo(x - r, y); c.closePath();
      c.fillStyle = "#fff"; c.fill(); c.strokeStyle = "#a8246e"; c.lineWidth = 1.8 * s; c.stroke();
      c.textAlign = "center"; c.fillStyle = "#a8246e"; c.font = `700 ${10 * s}px "Libre Franklin", Arial, sans-serif`;
      c.fillText(mark(i), x, y + 0.5 * s);
    });
    if (probe !== null) {
      c.beginPath(); c.arc(px(probe % NX), py((probe / NX) | 0), 8 * s, 0, 7);
      c.lineWidth = 4 * s; c.strokeStyle = "#fff"; c.stroke(); c.lineWidth = 2 * s; c.strokeStyle = "#13263a"; c.stroke();
    }
  }

  /* ---------- flow streaks ---------- */
  function sample(a, x, y) {
    const i = Math.min(NX - 2, Math.max(0, Math.floor(x))), j = Math.min(NY - 2, Math.max(0, Math.floor(y))), fx = x - i, fy = y - j, g = j * NX + i;
    return (a[g] * (1 - fx) + a[g + 1] * fx) * (1 - fy) + (a[g + NX] * (1 - fx) + a[g + NX + 1] * fx) * fy;
  }
  function drop() {
    let x, y;
    do { x = Math.random() * (NX - 1); y = Math.random() * (NY - 1); } while (onLand(x, y));
    return { x, y, age: Math.random() * 110 | 0 };
  }
  function restart(m) {
    m.parts = Array.from({ length: Math.round(Math.min(1500, W * H / dpr / dpr / 260)) }, drop);
    m.trails.clearRect(0, 0, W, H);
  }
  function flow(m, steps) {
    const c = m.trails;
    for (let n = 0; n < steps; n++) {
      c.globalCompositeOperation = "destination-in"; c.fillStyle = "rgba(0,0,0,.965)"; c.fillRect(0, 0, W, H);
      c.globalCompositeOperation = "source-over"; c.lineWidth = 1.25 * dpr; c.lineCap = "round";
      const slow = new Path2D(), fast = new Path2D();
      m.parts.forEach((p, i) => {
        const u = sample(m.u, p.x, p.y), v = sample(m.v, p.x, p.y), x = p.x + u * 42 / MX, y = p.y + v * 42 / MY;
        if (++p.age > 130 || x < -0.5 || y < -0.5 || x > NX - 0.5 || y > NY - 0.5 || onLand(x, y)) { m.parts[i] = Object.assign(drop(), { age: 0 }); return; }
        const line = u * u + v * v > 2.2 ? fast : slow;
        line.moveTo(px(p.x), py(p.y)); line.lineTo(px(x), py(y));
        p.x = x; p.y = y;
      });
      c.strokeStyle = "rgba(19,38,58,.62)"; c.stroke(slow);
      c.strokeStyle = "rgba(255,255,255,.95)"; c.stroke(fast);
    }
  }

  /* ---------- tide curve, clock, table ---------- */
  const lo = Math.min(...D.level.m), hi = Math.max(...D.level.m), cy = m => 60 - (m - lo) / (hi - lo) * 50;
  const level = x => {                                  // smooth curve through the hourly heights
    const i = Math.min(Math.floor(x), T - 2), f = x - i, a = D.level.m, p = [i - 1, i, i + 1, i + 2].map(k => a[Math.min(T - 1, Math.max(0, k))]);
    return p[1] + f / 2 * (p[2] - p[0] + f * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + f * (3 * (p[1] - p[2]) + p[3] - p[0])));
  };
  function drawCurve() {
    const w = $("curve").clientWidth, x = h => h / (T - 1) * w;
    let d = "";
    for (let h = 0; h <= T - 1 + 1e-9; h += 0.25) d += `${d ? "L" : "M"}${x(h).toFixed(1)} ${cy(level(Math.min(h, T - 1))).toFixed(1)}`;
    $("curve").innerHTML = `<path d="${d}L${w} 66L0 66Z" fill="#d3e7f0"/><path d="${d}" fill="none" stroke="#1f639a" stroke-width="2"/>
      <line id="now" y1="0" y2="66" stroke="#a8246e" stroke-width="2"/><circle id="bob" r="6" fill="#a8246e" stroke="#fff" stroke-width="2"/>`;
  }
  const speedAt = (m, g) => Math.hypot(m.u[g], m.v[g]);
  const siteCell = D.sites.map(([, la, lon]) => {
    let best = 0, dist = Infinity;
    for (let k = 0; k < N; k++) {
      const d = ((D.lat[D.rows[k]] - la) * 1.54) ** 2 + (D.lon[D.cols[k]] - lon) ** 2;
      if (d < dist) { dist = d; best = D.rows[k] * NX + D.cols[k]; }
    }
    return best;
  });
  $("channels").innerHTML = D.sites.map(([n], i) => `<tr><th scope="row"><span class="mk">${mark(i)}</span><em>${n}</em></th><td></td><td></td></tr>`).join("");
  function readouts() {
    const d = new Date(Date.parse(D.start + "Z") + t * 3600e3), opt = { timeZone: "UTC" };
    $("clock").textContent = d.toLocaleDateString("en-GB", { ...opt, day: "numeric", month: "short", year: "numeric" }) + ", " +
      d.toLocaleTimeString("en-GB", { ...opt, hour: "2-digit", minute: "2-digit" });
    const h = level(t), rising = level(Math.min(t + 0.1, T - 1)) >= level(Math.max(0, Math.min(t, T - 1.1)));
    const port = D.level.name.replace(/ \(.*/, "");
    $("height").textContent = `${port}: ${h < 0 ? "\u2212" : "+"}${Math.abs(h).toFixed(1)} m, ${rising ? "rising" : "falling"}`;
    $("time").value = t;
    $("time").setAttribute("aria-valuetext", $("clock").textContent + ", " + $("height").textContent);
    const x = t / (T - 1) * $("curve").clientWidth;
    $("now").setAttribute("x1", x); $("now").setAttribute("x2", x);
    $("bob").setAttribute("cx", x); $("bob").setAttribute("cy", cy(h));
    let s = 0;
    for (let k = 0; k < N; k++) {
      const g = D.rows[k] * NX + D.cols[k];
      s += (maps[0].u[g] - maps[1].u[g]) ** 2 + (maps[0].v[g] - maps[1].v[g]) ** 2;
    }
    $("rsub").textContent = `off by ${Math.sqrt(s / N).toFixed(2)} m/s right now`;
    [...$("channels").rows].forEach((row, i) => maps.forEach((m, j) => { row.cells[j + 1].textContent = (speedAt(m, siteCell[i]) * KNOT).toFixed(1); }));
    if (probe !== null) showTip();
  }

  /* ---------- point at a map ---------- */
  const tip = $("tip");
  let mouse = [0, 0];
  function showTip() {
    const v = maps.map(m => speedAt(m, probe));
    const row = (n, s) => `<div><span>${n}</span>${(s * KNOT).toFixed(1)} kn (${s.toFixed(2)} m/s)</div>`;
    tip.innerHTML = row("Answer", v[0]) + row(METHODS[method], v[1]);
    tip.style.display = "block";
    tip.style.left = Math.max(8, Math.min(mouse[0] + 16, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, Math.min(mouse[1] + 16, innerHeight - tip.offsetHeight - 8)) + "px";
  }
  for (const m of maps) {
    const move = e => {
      const r = m.stage.getBoundingClientRect(), c = Math.floor((e.clientX - r.left) / r.width * NX), y = NY - 1 - Math.floor((e.clientY - r.top) / r.height * NY);
      const g = c >= 0 && c < NX && y >= 0 && y < NY ? y * NX + c : -1, was = probe;
      mouse = [e.clientX, e.clientY];
      probe = g >= 0 && sea[g] ? g : null;
      if (probe === null) tip.style.display = "none"; else showTip();
      if (probe !== was) maps.forEach(overlay);
    };
    m.stage.addEventListener("pointermove", move);
    m.stage.addEventListener("pointerdown", move);
    m.stage.addEventListener("pointerleave", () => { probe = null; tip.style.display = "none"; maps.forEach(overlay); });
  }

  /* ---------- results chart ---------- */
  const SERIES = [["simple", "Simple classical method", "#b07a1e", "circle"], ["classical", "Grid solver", "#1f7fb5", "square"],
                  ["pinn", "Neural network", "#a8246e", "circle"], ["mean", "Average of network and solver", "#13263a", "diamond"]];
  function shape(kind, x, y, colour) {
    const a = `fill="${colour}" stroke="#fff" stroke-width="2"`;
    if (kind === "circle") return `<circle cx="${x}" cy="${y}" r="7.5" ${a}/>`;
    if (kind === "square") return `<rect x="${x - 6.5}" y="${y - 6.5}" width="13" height="13" ${a}/>`;
    return `<path d="M${x} ${y - 9}l9 9-9 9-9-9z" ${a}/>`;
  }
  $("names").innerHTML = SERIES.map(([, n, c, k]) => `<li><svg width="20" height="20" aria-hidden="true">${shape(k, 10, 10, c)}</svg>${n}</li>`).join("");
  function drawChart() {
    const w = $("chart").clientWidth || 800, narrow = w < 600, L = narrow ? 8 : 160, R = 20, step = narrow ? 64 : 50, top = narrow ? 24 : 8;
    const h = top + D.results.length * step + 30, x = v => L + v / 1.7 * (w - L - R);
    let s = "";
    for (const v of [0, 0.4, 0.8, 1.2, 1.6]) s += `<line x1="${x(v)}" x2="${x(v)}" y1="${top - 6}" y2="${h - 26}" stroke="#c9d6df"/><text class="q" x="${x(v)}" y="${h - 6}" text-anchor="${v ? "middle" : "start"}">${v || "0 m/s"}</text>`;
    D.results.forEach((r, i) => {
      const y = top + i * step + (narrow ? 36 : 24);
      s += narrow ? `<text x="0" y="${y - 22}">${r.label}</text>` : `<text x="0" y="${y + 5}">${r.label}</text>`;
      s += `<line x1="${x(Math.min(r.mean, r.pinn, r.classical))}" x2="${x(r.simple)}" y1="${y}" y2="${y}" stroke="#8fa3b3" stroke-width="2"/>`;
      s += SERIES.map(([k, n, c, m]) => `<g><title>${r.label}, ${n}: ${r[k].toFixed(2)} m/s</title>${shape(m, x(r[k]), y + ({ classical: -9, mean: 9 }[k] || 0), c)}</g>`).join("");
    });
    $("chart").setAttribute("viewBox", `0 0 ${w} ${h}`);
    $("chart").innerHTML = s;
  }
  $("numbers").innerHTML = `<thead><tr><th scope="col">Error in m/s</th>${SERIES.map(s => `<th scope="col">${s[1]}</th>`).join("")}</tr></thead><tbody>` +
    D.results.map(r => `<tr><th scope="row">${r.label}</th>${SERIES.map(([k]) => `<td>${r[k].toFixed(2)}</td>`).join("")}</tr>`).join("") + "</tbody>";

  /* ---------- run ---------- */
  function refresh() {
    $("rtitle").textContent = $("chead").textContent = METHODS[method];
    maps.forEach(m => { blend(m); shade(m); overlay(m); });
    readouts();
    if (!playing) maps.forEach(m => { m.trails.clearRect(0, 0, W, H); flow(m, 40); });     // a still picture still shows direction
  }
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(maps[0].stage.clientWidth * dpr), h = Math.round(maps[0].stage.clientHeight * dpr);
    if (w !== W || h !== H) {
      W = w; H = h;
      for (const m of maps) { for (const c of [m.base, m.trails, m.top]) { c.canvas.width = W; c.canvas.height = H; } restart(m); }
    }
    drawChart(); drawCurve(); refresh();
    drawCurve(); readouts();                              // the clock text may have changed the curve's width
  }
  function setPlaying(on) { playing = on; $("play").textContent = on ? "Pause" : "Play"; }
  $("play").addEventListener("click", () => setPlaying(!playing));
  $("time").addEventListener("input", e => { t = +e.target.value; refresh(); });
  setPlaying(playing);

  let last = 0, tick = 0;
  function loop(now) {
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
    last = now;
    if (playing) {
      t += dt * 0.45;
      if (t > T - 1) t = 0;
      if (tick++ % 3 === 0) { maps.forEach(m => { blend(m); shade(m); }); readouts(); }
      maps.forEach(m => flow(m, 1));
    }
    requestAnimationFrame(loop);
  }
  let wait;
  addEventListener("resize", () => { clearTimeout(wait); wait = setTimeout(resize, 120); });
  resize();
  if (document.fonts) document.fonts.ready.then(() => maps.forEach(overlay));
  requestAnimationFrame(loop);
})();
