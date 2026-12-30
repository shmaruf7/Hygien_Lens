import { site } from "../../site.config";
import { ChartIcon, CheckIcon, GitHubIcon, LockIcon, VideoIcon } from "@/components/Icons";
import { LogoMark } from "@/components/Logo";
import { canonical, displayName, kindOf, KIND_COLOR } from "@/lib/classes";
import { withBase } from "@/lib/paths";
import { getMetrics, getModelConfig, getModelSizeMB } from "@/lib/siteData";
import type { Metrics } from "@/lib/types";

// Links into the detector are plain <a> tags (full page loads) so the detector
// page always receives its cross-origin-isolation headers, which enable
// multi-threaded WASM.
const DETECTOR = withBase("/detector/");

const pct = (v?: number) => (typeof v === "number" ? (v <= 1 ? v * 100 : v).toFixed(1) : null);
const num = (v?: number) => (typeof v === "number" ? (v <= 1 ? v : v / 100).toFixed(2) : null);

const ROW_ORDER = ["hairnet", "chef_hat", "gloves", "mask", "no_hairnet", "no_gloves", "no_mask", "person"];

function perClass(metrics: Metrics | null) {
  const out: Record<string, { precision?: number; recall?: number; map50?: number }> = {};
  for (const [k, v] of Object.entries(metrics?.perClass ?? {})) out[canonical(k)] = v;
  return out;
}

/* ---------- hero illustration (static; mirrors the detector's drawing style) */
const W = 560;
const H = 360;
const at = (x: number, y: number, w?: number, h?: number): React.CSSProperties => ({
  left: `${(x / W) * 100}%`,
  top: `${(y / H) * 100}%`,
  ...(w !== undefined ? { width: `${(w / W) * 100}%` } : {}),
  ...(h !== undefined ? { height: `${(h / H) * 100}%` } : {}),
});

function MockCamera({ latency, backend }: { latency: number | null; backend?: string }) {
  const ok = { background: "var(--mint)" };
  const bad = { background: "var(--orange)" };
  return (
    <div className="cam" role="img" aria-label="Illustration: two kitchen staff. Hairnets and a mask are detected; one person has no gloves.">
      <div className="cam-head mono">
        <span>
          <span className="rec" />
          CAM-01 · PREP STATION
        </span>
        <span>{latency ? `${latency.toFixed(0)} ms${backend ? ` · ${backend === "webgpu" ? "WebGPU" : "WASM"}` : ""}` : "ILLUSTRATION"}</span>
      </div>
      <div className="mock-stage">
        <div style={{ left: 0, right: 0, bottom: 0, height: "25%", background: "#3B4744" }} />
        <div style={{ ...at(70, 70, 120, 120), borderRadius: "50% 50% 44% 44%", background: "#55625F" }} />
        <div style={{ ...at(40, 180, 180, 190), borderRadius: "60px 60px 0 0", background: "#4A5754" }} />
        <div className="mock-box" style={at(58, 56, 146, 72)} />
        <div className="mock-tag" style={{ ...at(58, 32), ...ok }}>hairnet 0.94</div>
        <div className="mock-box" style={at(92, 126, 78, 46)} />
        <div className="mock-tag" style={{ ...at(176, 138), ...ok }}>mask 0.91</div>
        <div style={{ ...at(330, 90, 110, 110), borderRadius: "50% 50% 44% 44%", background: "#5B6865" }} />
        <div style={{ ...at(300, 190, 170, 180), borderRadius: "60px 60px 0 0", background: "#4F5C59" }} />
        <div className="mock-box bad" style={at(452, 240, 74, 70)} />
        <div className="mock-tag" style={{ ...at(418, 316), ...bad }}>no_gloves 0.83</div>
        <div className="mock-box" style={at(318, 76, 136, 66)} />
        <div className="mock-tag" style={{ ...at(318, 52), ...ok }}>hairnet 0.88</div>
      </div>
      <div className="cam-tiles">
        <div className="cam-tile" style={{ background: "#16302C" }}>
          <div className="k" style={{ color: "#8FB5AD" }}>COMPLIANT</div>
          <div className="v" style={{ color: "var(--mint)" }}>1 / 2 staff</div>
        </div>
        <div className="cam-tile" style={{ background: "#3A2516" }}>
          <div className="k" style={{ color: "#E8B48C" }}>VIOLATION</div>
          <div className="v" style={{ color: "#FDBA74" }}>Gloves missing</div>
        </div>
      </div>
    </div>
  );
}

function Stat({ value, label, pendingNote }: { value: string | null; label: string; pendingNote: string }) {
  return (
    <div>
      <div className={`stat-v${value ? "" : " pending"}`}>{value ?? "—"}</div>
      <div className="stat-k">{label}</div>
      {!value && <div className="stat-note">{pendingNote}</div>}
    </div>
  );
}

// The wording follows what was really measured (testType in metrics.json).
const TEST_LABEL = {
  "held-out-kitchen": "mAP@50 on a kitchen never used in training",
  "public-test": "mAP@50 on held-back public images",
  validation: "mAP@50 on validation images",
  none: "mAP@50 on test images",
};
const TEST_CLAIM = {
  "held-out-kitchen": "Every number here comes from the evaluation script in the repository and is measured on a kitchen the model never saw during training.",
  "public-test":
    "Every number here is measured on images from the public datasets that were kept out of training. They can show similar places to the training images, so expect lower accuracy in a new kitchen.",
  validation:
    "These are validation numbers. The same images helped pick the best model, so they are optimistic.",
  none: "Numbers appear here only after the model has been measured on images kept out of training.",
};

export default function Home() {
  const cfg = getModelConfig();
  const metrics = getMetrics();
  const sizeMB = getModelSizeMB(cfg) ?? metrics?.modelSizeMB ?? null;
  const pc = perClass(metrics);
  const map50 = pct(metrics?.map50);
  const rank = (c: string) => (ROW_ORDER.includes(c) ? ROW_ORDER.indexOf(c) : 99);
  const classes = Array.from(new Set((cfg?.classes ?? ROW_ORDER.slice(0, 6)).map(canonical))).sort(
    (a, b) => rank(a) - rank(b),
  );
  const hasMetrics = Object.keys(pc).length > 0;
  const precisionLabel = cfg?.wasmUrl ? "ONNX FP32 + INT8" : `ONNX ${cfg?.precision ?? "FP32"}`;
  const hasGitHub = !site.githubUrl.includes("your-username");

  return (
    <div style={{ minHeight: "100vh" }}>
      <a href="#main" className="sr-only">
        Skip to content
      </a>
      {/* NAV */}
      <header className="site-header">
        <nav className="wrap site-nav" aria-label="Main">
          <a href="#top" className="brand">
            <LogoMark />
            <span className="brand-name">{site.name}</span>
          </a>
          <div className="nav-links">
            <a href="#how">How it works</a>
            <a href="#model">Model</a>
            <a href="#privacy">Privacy</a>
            <a href="#research">Research</a>
          </div>
          <div className="nav-actions">
            {hasGitHub && (
              <a href={site.githubUrl} className="btn btn-outline" aria-label="GitHub repository">
                <GitHubIcon />
                <span className="gh-text">GitHub</span>
              </a>
            )}
            <a href={DETECTOR} className="btn btn-dark">
              Launch detector
            </a>
          </div>
        </nav>
      </header>

      <main id="main">
        {/* HERO */}
        <section id="top" className="wrap hero">
          <div className="hero-copy">
            <div className="hero-badge">
              <span className="dot" /> Runs 100% in your browser
            </div>
            <h1>Food-safety compliance, checked frame by frame.</h1>
            <p className="hero-lede">
              {site.name} detects hairnets, chef hats, gloves and masks on kitchen staff from a webcam or CCTV still, using a YOLO
              model that runs on your device. No server, no uploads.
            </p>
            <div className="hero-ctas">
              <a href={`${DETECTOR}#webcam`} className="btn btn-teal btn-lg">
                <VideoIcon size={18} />
                Try with webcam
              </a>
              <a href={`${DETECTOR}#image`} className="btn btn-outline btn-lg" style={{ fontWeight: 600 }}>
                Upload an image
              </a>
            </div>
            <div className="hero-checks">
              <span>
                <CheckIcon style={{ color: "var(--teal)" }} />
                No account needed
              </span>
              <span>
                <CheckIcon style={{ color: "var(--teal)" }} />
                WebGPU with WASM fallback
              </span>
              <span>
                <CheckIcon style={{ color: "var(--teal)" }} />
                Open source
              </span>
            </div>
          </div>
          <div className="hero-visual">
            <MockCamera latency={metrics?.browserLatencyMs ?? null} backend={metrics?.browserLatencyBackend} />
          </div>
        </section>

        {/* STATS */}
        <section className="stats" aria-label="Key numbers">
          <div className="wrap stats-grid">
            <Stat value={map50 ? `${map50}%` : null} label={TEST_LABEL[metrics?.testType ?? "none"]} pendingNote="pending: evaluate model" />
            <Stat
              value={sizeMB ? `${sizeMB < 10 ? sizeMB.toFixed(1) : sizeMB.toFixed(0)} MB` : null}
              label={cfg?.wasmUrl ? "quantised ONNX model" : "ONNX model download"}
              pendingNote="pending: export model"
            />
            <Stat
              value={metrics?.browserLatencyMs ? `${metrics.browserLatencyMs.toFixed(0)} ms` : null}
              label={`per frame${metrics?.browserLatencyDevice ? ` on ${metrics.browserLatencyDevice}` : " on a laptop"}`}
              pendingNote="pending: run Benchmark"
            />
            <Stat value="0 bytes" label="of video sent to a server" pendingNote="" />
          </div>
        </section>

        {/* HOW IT WORKS */}
        <section id="how" className="wrap section">
          <div className="eyebrow">How it works</div>
          <h2 className="big">From camera frame to compliance verdict in four steps.</h2>
          <div className="steps">
            {[
              ["Capture", "The browser reads your webcam with getUserMedia, or an image or video you drop in."],
              ["Pre-process", `Each frame is resized to ${cfg?.inputSize ?? 640} pixels and normalised into a tensor inside a Web Worker.`],
              ["Detect", "A fine-tuned YOLO model runs in ONNX Runtime Web on the GPU (WebGPU) or CPU (WASM)."],
              ["Decide", "Boxes are linked to each person, smoothed over the last frames, and turned into a verdict and a log entry."],
            ].map(([t, d], i) => (
              <div className="card step" key={t}>
                <div className="n">0{i + 1}</div>
                <h3>{t}</h3>
                <p>{d}</p>
              </div>
            ))}
          </div>
        </section>

        {/* MODEL CARD */}
        <section id="model" className="model">
          <div className="wrap section model-inner">
            <div className="model-copy">
              <div className="eyebrow" style={{ color: "var(--mint)" }}>
                Model card
              </div>
              <h2>Small enough for a browser. Measured honestly.</h2>
              <p>
                Trained on the kitchen-hygiene datasets listed below. {TEST_CLAIM[metrics?.testType ?? "none"]}
              </p>
              {hasGitHub && (
                <a href={site.notebookUrl} style={{ color: "var(--mint)", fontWeight: 600, fontSize: 15 }}>
                  Read the training notebook →
                </a>
              )}
            </div>
            <div className="model-table-wrap">
              <table className="model-table">
                <thead>
                  <tr>
                    <th>CLASS</th>
                    <th>PRECISION</th>
                    <th>RECALL</th>
                    <th>mAP@50</th>
                  </tr>
                </thead>
                <tbody>
                  {classes.map((c) => {
                    const m = pc[c];
                    const cell = (v?: number) => {
                      const s = num(v);
                      return <td className={s ? "" : "pending"}>{s ?? "—"}</td>;
                    };
                    return (
                      <tr key={c}>
                        <td>
                          <span className="swatch" style={{ background: KIND_COLOR[kindOf(c)] }} />
                          {displayName(c)}
                        </td>
                        {cell(m?.precision)}
                        {cell(m?.recall)}
                        {cell(m?.map50)}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <div className="model-specs mono">
                <span>ARCH · {cfg?.arch ?? "YOLO26n"}</span>
                <span>
                  INPUT · {cfg?.inputSize ?? 640}×{cfg?.inputSize ?? 640}
                </span>
                <span>FORMAT · {precisionLabel}</span>
                <span>RUNTIME · onnxruntime-web</span>
              </div>
              {!hasMetrics && (
                <p className="model-note">
                  Results pending. The training notebook writes <code>public/models/metrics.json</code>, and this table
                  fills in from it on the next deploy.
                </p>
              )}
              {metrics?.testSet && <p className="model-note">Test set: {metrics.testSet}</p>}
            </div>
          </div>
        </section>

        {/* PRIVACY */}
        <section id="privacy" className="wrap section privacy-grid">
          <div>
            <div className="eyebrow">Built for kitchens</div>
            <h2>Privacy by design, not by policy.</h2>
          </div>
          <div className="card feature">
            <LockIcon size={28} style={{ color: "var(--teal)" }} />
            <h3>Frames stay on device</h3>
            <p>Inference happens in the browser tab. Nothing is recorded or uploaded. A report is saved only when you export one.</p>
          </div>
          <div className="card feature">
            <ChartIcon size={28} style={{ color: "var(--teal)" }} />
            <h3>Shift reports</h3>
            <p>A session log counts violations by type, person and time, and exports as CSV for a supervisor.</p>
          </div>
        </section>

        {/* LIMITATIONS + DATASETS */}
        <section id="limitations" className="wrap limits" aria-label="Limitations and datasets">
          <div className="card">
            <h3>Known limitations</h3>
            <ul>
              <li>A research prototype, not a certified food-safety system. A person should confirm each alert.</li>
              <li>Small items such as gloves are hard to see from high CCTV angles, at low resolution or under motion blur.</li>
              <li>Crowded or overlapping staff can be merged or given each other&apos;s items.</li>
              <li>A hairnet or any chef hat counts as hair covered. Baseball caps and other hats do not. A plain cap can be mistaken for a chef hat.</li>
              <li>Hair hanging out of a hairnet or hat is estimated from the picture. Hair that is tied back, behind the shoulders or in shadow can be missed.</li>
              <li>A rule with no visible evidence (for example, hands out of frame) counts as unknown, not as a violation.</li>
              <li>It has not been tested in a kitchen of its own yet, only on public pictures.</li>
              <li>Public datasets may not represent every kitchen, uniform colour, skin tone or lighting condition.</li>
            </ul>
          </div>
          <div className="card">
            <h3>Datasets &amp; licences</h3>
            {site.datasets.map((d) => (
              <div className="ds-row" key={d.name}>
                <a href={d.url}>{d.name}</a>
                <span className="lic">{d.license}</span>
              </div>
            ))}
            <p className="note">Pictures were regrouped and re-split, and incorrectly worn masks count as no_mask. No dataset pictures are published here.</p>
          </div>
        </section>

        {/* RESEARCH CTA */}
        <section id="research" className="wrap cta">
          <div className="cta-box">
            <div style={{ flex: "1 1 480px", minWidth: 0 }}>
              <h2>A research prototype, open to inspection.</h2>
              <p>The training code, the exact data split, the model card and the limitations are all part of the project.</p>
            </div>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
              {hasGitHub && (
                <a href={site.githubUrl} className="btn btn-dark btn-lg">
                  View repository
                </a>
              )}
              <a href="#model" className="btn btn-outline btn-lg" style={{ borderColor: "#B9D6CF", fontWeight: 600 }}>
                Model card
              </a>
            </div>
          </div>
          {site.demoVideo && (
            <video className="demo-video" src={withBase(site.demoVideo)} controls muted playsInline preload="metadata" />
          )}
        </section>
      </main>

      {/* FOOTER */}
      <footer className="footer">
        <div className="wrap footer-top">
          <div style={{ flex: "2 1 280px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, color: "#fff" }}>
              <LogoMark size={28} inverted />
              <span style={{ fontFamily: "var(--font-display)", fontWeight: 700, fontSize: 18 }}>{site.name}</span>
            </div>
            <p style={{ fontSize: 14, lineHeight: 1.6, margin: "14px 0 0", maxWidth: 320 }}>{site.tagline}</p>
          </div>
          <div className="footer-col">
            <div className="h">PRODUCT</div>
            <a href={DETECTOR}>Live detector</a>
            <a href="#how">How it works</a>
            <a href="#model">Model card</a>
          </div>
          <div className="footer-col">
            <div className="h">RESEARCH</div>
            {hasGitHub && <a href={site.githubUrl}>GitHub</a>}
            <a href="#limitations">Datasets &amp; licences</a>
            <a href="#limitations">Limitations</a>
          </div>
          <div className="footer-col">
            <div className="h">AUTHOR</div>
            <span style={{ color: "#D6E0DD" }}>{site.author}</span>
            {site.portfolioUrl && <a href={site.portfolioUrl}>Portfolio</a>}
            {site.linkedinUrl && <a href={site.linkedinUrl}>LinkedIn</a>}
          </div>
        </div>
        <div className="wrap footer-bottom">
          <span>
            © {site.year} {site.author}. Research prototype, not a certified safety system.
          </span>
          <span className="mono">
            {site.version} · {site.license}
          </span>
        </div>
      </footer>
    </div>
  );
}
