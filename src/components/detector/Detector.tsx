"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertIcon,
  CameraIcon,
  CheckIcon,
  DownloadIcon,
  ImageIcon,
  PauseIcon,
  PlayIcon,
  StopIcon,
  SwitchIcon,
  UploadIcon,
  VideoIcon,
} from "@/components/Icons";
import { LogoMark } from "@/components/Logo";
import { LOOSE_COLOR, RULES, RULE_IDS, canonical, displayName, kindOf, ruleOf, KIND_COLOR, type RuleId } from "@/lib/classes";
import { ComplianceTracker, groupPeople, resolveConflicts, type TrackedPerson } from "@/lib/compliance";
import { download, stamp, toCSV, type LogEntry } from "@/lib/csv";
import { BASE_PATH, withBase } from "@/lib/paths";
import type { BackendPref, Box, Detection, ModelConfig } from "@/lib/types";
import type { WorkerIn, WorkerOut } from "@/workers/detector.worker";

type Mode = "webcam" | "image" | "video";
type Loaded = Extract<WorkerOut, { type: "loaded" }>;
type ModelState =
  | { status: "loading"; progress?: number }
  | { status: "ready"; info: Loaded }
  | { status: "missing"; url: string }
  | { status: "error"; message: string };

const DEFAULT_CONFIG: ModelConfig = {
  name: "HygieneLens",
  arch: "YOLO26n",
  url: "/models/hygienelens.onnx",
  format: "auto",
  inputSize: 640,
  classes: ["gloves", "hairnet", "mask", "no_gloves", "no_hairnet", "no_mask", "person", "chef_hat"],
  personClass: "person",
  defaults: { confidence: 0.5, iou: 0.45, rules: ["hairnet", "gloves"] },
  smoothing: { window: 12, minHits: 7 },
};

const ROW_ORDER = ["hairnet", "chef_hat", "mask", "gloves", "no_hairnet", "loose_hair", "no_mask", "no_gloves", "person"];
const SIDE_COLOR = { ok: "#0F766E", violation: "#EA580C", person: "#9FB1AC", other: "#8B5CF6" };
const LOOSE_SIDE_COLOR = "#DB2777";
/** the worker keeps everything above this; the slider filters on the main thread (instant, no re-inference) */
const WORKER_CONF = 0.1;
/** with more items than this, the picture gets shorter labels */
const CROWDED = 8;
const hairOf = (c: ModelConfig) => (c.hair ? { url: withBase(c.hair.url), limit: c.hair.limit } : undefined);
const ORT_PATH = process.env.NEXT_PUBLIC_ORT_WASM_PATH || undefined;
const time = (d: Date) => d.toLocaleTimeString([], { hour12: false });

interface FrameView {
  counts: Record<string, number>;
  people: TrackedPerson[];
  compliant: number;
  violating: number;
  unknown: number;
  total: number;
}
const EMPTY_VIEW: FrameView = { counts: {}, people: [], compliant: 0, violating: 0, unknown: 0, total: 0 };
/** most log entries kept in memory; the panel shows the latest 200 and the CSV holds all of them */
const MAX_LOG = 20000;
const list = (rules: RuleId[]) => rules.map((r) => RULES[r].label.toLowerCase()).join(" and ");

function beep(ac: AudioContext | null) {
  if (!ac) return;
  const osc = ac.createOscillator();
  const gain = ac.createGain();
  const t = ac.currentTime;
  osc.frequency.value = 880;
  gain.gain.setValueAtTime(0.15, t);
  gain.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
  osc.connect(gain).connect(ac.destination);
  osc.start(t);
  osc.stop(t + 0.25);
}

export default function Detector() {
  const [mode, setMode] = useState<Mode>("webcam");
  const [cfg, setCfg] = useState<ModelConfig>(DEFAULT_CONFIG);
  const [model, setModel] = useState<ModelState>({ status: "loading" });
  const [modelName, setModelName] = useState("");
  const [backendPref, setBackendPref] = useState<BackendPref>("auto");
  const [conf, setConf] = useState(0.5);
  const [rules, setRules] = useState<RuleId[]>(["hairnet", "gloves"]);
  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [sound, setSound] = useState(false);
  const [paused, setPaused] = useState(false);
  const [camLabel, setCamLabel] = useState("");
  const [camCount, setCamCount] = useState(0);
  const [hasImage, setHasImage] = useState(false);
  const [perf, setPerf] = useState({ fps: 0, ms: 0, size: "" });
  const [view, setView] = useState<FrameView>(EMPTY_VIEW);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [bench, setBench] = useState<{ median: number; p90: number; runs: number; backend: string } | null>(null);
  const [benching, setBenching] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  /** the second model, which measures loose hair */
  const [hairReady, setHairReady] = useState(false);
  const [hairError, setHairError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const workerRef = useRef<Worker | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const videoUrlRef = useRef<string | null>(null);
  const imageRef = useRef<ImageBitmap | null>(null);
  const modelFileRef = useRef<File | null>(null);
  const rafRef = useRef(0);
  const busyRef = useRef(false);
  const readyRef = useRef(false);
  const reqRef = useRef(0);
  const staleRef = useRef(0);
  const rawRef = useRef<Detection[]>([]);
  const shownRef = useRef<Detection[]>([]);
  const peopleRef = useRef<TrackedPerson[]>([]);
  const dimsRef = useRef({ w: 0, h: 0 });
  const labelsRef = useRef<string[]>([]);
  const trackerRef = useRef(new ComplianceTracker(12, 7));
  const fpsRef = useRef({ n: 0, t0: 0, ms: 0 });
  const camIdsRef = useRef<string[]>([]);
  const camIdxRef = useRef(0);
  const freshImageRef = useRef(false);
  /** goes up whenever the source changes, so a camera or file that opens late can tell it is no longer wanted */
  const sourceRef = useRef(0);
  const soundRef = useRef(sound);
  const audioRef = useRef<AudioContext | null>(null);
  soundRef.current = sound;
  // live copies for the animation loop
  const modeRef = useRef(mode);
  const confRef = useRef(conf);
  const rulesRef = useRef(rules);
  const cfgRef = useRef(cfg);
  modeRef.current = mode;
  confRef.current = conf;
  rulesRef.current = rules;
  cfgRef.current = cfg;

  const addLog = useCallback((e: Omit<LogEntry, "time"> & { time?: Date }) => {
    setLog((l) => [{ time: e.time ?? new Date(), source: modeRef.current, ...e } as LogEntry, ...l].slice(0, MAX_LOG));
  }, []);

  // ------------------------------------------------------------- drawing
  const drawOverlay = useCallback((g: CanvasRenderingContext2D, w: number) => {
    const c = canvasRef.current!;
    const k = Math.max(1, w / Math.max(1, c.clientWidth || w));
    const h = dimsRef.current.h;
    const font = `500 ${Math.round(12 * k)}px "JetBrains Mono", ui-monospace, monospace`;
    g.font = font;
    g.textBaseline = "top";
    const padX = 6 * k;
    const tagH = 19 * k;

    // Labels never cover each other: each takes the first free place around its box.
    const taken: { x: number; y: number; w: number }[] = [];
    const tag = (text: string, places: [number, number][], bg: string, fg = "#0E1B1A", optional = false) => {
      const tw = g.measureText(text).width + padX * 2;
      const spots = places.map(([px, py]) => ({ x: Math.min(Math.max(0, px), w - tw), y: Math.min(Math.max(0, py), h - tagH), w: tw }));
      const spot = spots.find((s) => !taken.some((t) => s.x < t.x + t.w && t.x < s.x + s.w && Math.abs(s.y - t.y) < tagH));
      if (!spot && optional) return;
      const { x: tx, y } = spot ?? spots[0];
      taken.push({ x: tx, y, w: tw });
      g.fillStyle = bg;
      g.beginPath();
      g.roundRect(tx, y, tw, tagH, 4 * k);
      g.fill();
      g.fillStyle = fg;
      g.fillText(text, tx + padX, y + 3.5 * k);
    };

    // people (person-class boxes are drawn dashed; inferred people only get a tag)
    const personDrawn = labelsRef.current.includes("person");
    for (const p of peopleRef.current) {
      const bad = p.verdict === "violation";
      if (personDrawn) {
        g.save();
        g.setLineDash([6 * k, 5 * k]);
        g.lineWidth = 1.5 * k;
        g.strokeStyle = bad ? "rgba(251,146,60,0.8)" : "rgba(159,177,172,0.75)";
        g.strokeRect(p.box.x1, p.box.y1, p.box.x2 - p.box.x1, p.box.y2 - p.box.y1);
        g.restore();
      }
    }

    // Boxes for rules that are switched off would only hide the ones that matter.
    const items = shownRef.current.filter((d) => {
      const r = ruleOf(d.label);
      return d.label !== "person" && (r === null || rulesRef.current.includes(r));
    });
    // In a crowded picture the labels would cover the people, so only problems keep one.
    const crowded = items.length > CROWDED;
    const labels: { text: string; box: Box; color: string; below?: boolean }[] = [];
    for (const d of items) {
      const kind = kindOf(d.label);
      const color = KIND_COLOR[kind];
      const bw = d.x2 - d.x1;
      const bh = d.y2 - d.y1;
      if (kind === "violation") {
        g.fillStyle = "rgba(251,146,60,0.12)";
        g.fillRect(d.x1, d.y1, bw, bh);
      }
      g.lineWidth = 2 * k;
      g.strokeStyle = color;
      g.beginPath();
      g.roundRect(d.x1, d.y1, bw, bh, 5 * k);
      g.stroke();
      if (d.loose?.tooMuch && rulesRef.current.includes("loose")) {
        const b = d.loose.box;
        g.save();
        g.fillStyle = "rgba(244,114,182,0.1)";
        g.strokeStyle = LOOSE_COLOR;
        g.setLineDash([4 * k, 3 * k]);
        g.beginPath();
        g.roundRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1, 5 * k);
        g.fill();
        g.stroke();
        g.restore();
        labels.push({ text: RULES.loose.eventLabel, box: b, color: LOOSE_COLOR, below: true });
      }
      if (crowded && kind !== "violation") continue;
      labels.push({ text: crowded ? displayName(d.label) : `${displayName(d.label)} ${d.score.toFixed(2)}`, box: d, color });
    }
    for (const { text, box, color, below } of labels) {
      const gap = 3 * k;
      const tw = g.measureText(text).width + padX * 2;
      const up: [number, number][] = [[box.x1, box.y1 - tagH - gap], [box.x2 - tw, box.y1 - tagH - gap]];
      const down: [number, number][] = [[box.x1, box.y2 + gap], [box.x2 - tw, box.y2 + gap]];
      const beside: [number, number][] = [[box.x2 + gap, box.y1], [box.x1 - tw - gap, box.y1], [box.x1, box.y1 - 2 * (tagH + gap)]];
      tag(text, below ? [...down, ...beside, ...up] : [...up, ...down, ...beside], color, undefined, crowded);
    }
    // Names go last, in whatever room is left. In a crowd only the letter is shown.
    for (const p of peopleRef.current) {
      const color = p.verdict === "violation" ? "#FDBA74" : p.verdict === "compliant" ? "#5EEAD4" : "#D6E0DD";
      const { x1, y1, y2 } = p.box;
      const places: [number, number][] = personDrawn
        ? [[x1 + 4 * k, y2 - tagH - 4 * k], [x1 + 4 * k, y2 - 2 * tagH - 8 * k], [x1 + 4 * k, (y1 + y2) / 2]]
        : [[x1, y2 + 4 * k], [x1, y2 + tagH + 8 * k]];
      tag(crowded ? p.label.replace("Staff ", "") : p.label.replace("Staff ", "STAFF "), places, "rgba(14,27,26,0.85)", color, crowded);
    }
  }, []);

  const drawFrame = useCallback(
    (src: CanvasImageSource, w: number, h: number) => {
      const c = canvasRef.current;
      if (!c || !w || !h) return;
      if (c.width !== w) c.width = w;
      if (c.height !== h) c.height = h;
      const g = c.getContext("2d");
      if (!g) return;
      g.drawImage(src, 0, 0, w, h);
      drawOverlay(g, w);
    },
    [drawOverlay],
  );

  // ------------------------------------------------------------- results → verdicts
  const process = useCallback(
    // `newFrame` is false when only a setting changed: that must not count as a video frame
    (raw: Detection[], newFrame: boolean) => {
      const { w, h } = dimsRef.current;
      const shown = resolveConflicts(raw.filter((d) => d.score >= confRef.current));
      shownRef.current = shown;
      const usePerson = labelsRef.current.includes("person");
      const people = groupPeople(shown, usePerson, w, h);
      const tracker = trackerRef.current;
      // a single image has no history to smooth over; video and webcam use model.json smoothing
      const still = modeRef.current === "image";
      if (still) {
        tracker.setSmoothing(1, 1);
        tracker.reset();
      } else tracker.setSmoothing(cfgRef.current.smoothing.window, cfgRef.current.smoothing.minHits);
      const summary = still || newFrame ? tracker.update(people, rulesRef.current) : tracker.summarize(rulesRef.current);
      peopleRef.current = summary.people;
      if (newFrame) {
        if (soundRef.current && summary.events.some((ev) => ev.kind === "violation")) beep(audioRef.current);
        for (const ev of summary.events) {
          addLog({
            time: ev.time,
            kind: ev.kind,
            staff: ev.staff,
            rule: ev.rule,
            text: `${ev.kind === "resolved" ? "Resolved · " : ""}${RULES[ev.rule].eventLabel} · ${ev.staff}`,
          });
        }
      }
      const counts: Record<string, number> = {};
      for (const d of shown) {
        counts[d.label] = (counts[d.label] ?? 0) + 1;
        if (d.loose?.tooMuch) counts.loose_hair = (counts.loose_hair ?? 0) + 1;
      }
      setView({ counts, people: summary.people, compliant: summary.compliant, violating: summary.violating, unknown: summary.unknown, total: summary.total });
    },
    [addLog],
  );

  const redrawImage = useCallback(() => {
    const img = imageRef.current;
    if (img) drawFrame(img, img.width, img.height);
  }, [drawFrame]);

  const send = useCallback((msg: WorkerIn, transfer: Transferable[] = []) => {
    workerRef.current?.postMessage(msg, transfer);
  }, []);

  const detectImage = useCallback(async () => {
    const img = imageRef.current;
    if (!img || !readyRef.current) return;
    const copy = await createImageBitmap(img);
    busyRef.current = true;
    send({ type: "detect", id: ++reqRef.current, bitmap: copy, conf: Math.min(WORKER_CONF, confRef.current), iou: cfgRef.current.defaults.iou, sizes: cfgRef.current.stillSizes, hair: "all" }, [copy]);
  }, [send]);

  // ------------------------------------------------------------- worker
  const loadModel = useCallback(
    async (opts: { file?: File; backend?: BackendPref } = {}) => {
      readyRef.current = false;
      setModel({ status: "loading" });
      setBench(null);
      const c = cfgRef.current;
      const file = opts.file ?? modelFileRef.current;
      const backend = opts.backend ?? backendPref;
      if (file) {
        modelFileRef.current = file;
        setModelName(file.name);
        const buffer = await file.arrayBuffer();
        send(
          { type: "load", basePath: BASE_PATH, ortPath: ORT_PATH, buffer, fileName: file.name, classes: c.classes, inputSize: c.inputSize, format: c.format, backend, hair: hairOf(c) },
          [buffer],
        );
      } else {
        setModelName(c.url.split("/").pop() || c.name);
        send({
          type: "load",
          basePath: BASE_PATH, ortPath: ORT_PATH,
          modelUrl: withBase(c.url),
          wasmModelUrl: c.wasmUrl ? withBase(c.wasmUrl) : undefined,
          classes: c.classes,
          inputSize: c.inputSize,
          format: c.format,
          backend,
          hair: hairOf(c),
        });
      }
    },
    [backendPref, send],
  );

  useEffect(() => {
    const worker = new Worker(new URL("../../workers/detector.worker.ts", import.meta.url), { type: "module" });
    workerRef.current = worker;

    worker.onerror = (e) => {
      readyRef.current = false;
      setModel({
        status: "error",
        message: `The detector worker could not start${e.message ? `: ${e.message}` : ""}. If you host the site yourself, make sure /_next/static/ files are served with the Cross-Origin-Embedder-Policy header (see vercel.json).`,
      });
    };

    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      const m = e.data;
      switch (m.type) {
        case "progress":
          setModel({ status: "loading", progress: m.total ? m.loaded / m.total : undefined });
          break;
        case "loaded":
          labelsRef.current = m.labels;
          readyRef.current = true;
          busyRef.current = false;
          setModel({ status: "ready", info: m });
          addLog({ kind: "info", text: `Model loaded · ${m.backend.toUpperCase()} · ${(m.loadMs / 1000).toFixed(1)} s` });
          if (modeRef.current === "image" && imageRef.current) {
            freshImageRef.current = true;
            void detectImage();
          }
          break;
        case "hair":
          setHairError(m.ready ? null : (m.message ?? "unknown error"));
          setHairReady(m.ready);
          break;
        case "missing":
          setModel({ status: "missing", url: m.url });
          break;
        case "error":
          busyRef.current = false;
          if (m.during === "load") setModel({ status: "error", message: m.message });
          else if (m.during === "bench") {
            setBenching(false);
            setNotice(`Benchmark failed: ${m.message}`);
          } else console.warn("[detector]", m.message);
          break;
        case "bench":
          busyRef.current = false;
          setBenching(false);
          setBench((b) => ({ median: m.medianMs, p90: m.p90Ms, runs: m.runs, backend: b?.backend ?? "" }));
          break;
        case "result": {
          busyRef.current = false;
          if (m.id <= staleRef.current) break;
          dimsRef.current = { w: m.width, h: m.height };
          rawRef.current = m.detections;
          const f = fpsRef.current;
          const now = performance.now();
          f.n += 1;
          f.ms = f.ms ? f.ms * 0.8 + m.inferMs * 0.2 : m.inferMs;
          if (modeRef.current === "image") {
            setPerf({ fps: 0, ms: m.inferMs, size: `${m.inW}×${m.inH}` });
            process(m.detections, freshImageRef.current);
            freshImageRef.current = false;
            redrawImage();
          } else {
            if (now - f.t0 > 1000) {
              setPerf({ fps: (f.n * 1000) / (now - f.t0 || 1), ms: f.ms, size: `${m.inW}×${m.inH}` });
              f.n = 0;
              f.t0 = now;
            }
            process(m.detections, true);
          }
          break;
        }
      }
    };

    // config, then model
    (async () => {
      let c = DEFAULT_CONFIG;
      try {
        const r = await fetch(withBase("/models/model.json"), { cache: "no-cache" });
        if (r.ok) c = { ...DEFAULT_CONFIG, ...(await r.json()) };
      } catch {
        /* keep defaults */
      }
      c.classes = c.classes.map((x) => x);
      cfgRef.current = c;
      setCfg(c);
      setConf(c.defaults.confidence);
      confRef.current = c.defaults.confidence;
      const r0 = c.defaults.rules.filter((r): r is RuleId => (RULE_IDS as string[]).includes(r));
      setRules(r0);
      rulesRef.current = r0;
      trackerRef.current.setSmoothing(c.smoothing.window, c.smoothing.minHits);
      setModelName(c.url.split("/").pop() || c.name);
      send({
        type: "load",
        basePath: BASE_PATH, ortPath: ORT_PATH,
        modelUrl: withBase(c.url),
        wasmModelUrl: c.wasmUrl ? withBase(c.wasmUrl) : undefined,
        classes: c.classes,
        inputSize: c.inputSize,
        format: c.format,
        backend: "auto",
        hair: hairOf(c),
      });
    })();

    const h = window.location.hash.replace("#", "");
    if (h === "image" || h === "video" || h === "webcam") setMode(h);
    addLog({ kind: "info", text: "Session started" });

    return () => {
      sourceRef.current++;
      worker.terminate();
      cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ------------------------------------------------------------- live loop
  const tick = useCallback(() => {
    rafRef.current = requestAnimationFrame(tick);
    const v = videoRef.current;
    if (!v || v.readyState < 2 || !v.videoWidth) return;
    dimsRef.current = { w: v.videoWidth, h: v.videoHeight };
    drawFrame(v, v.videoWidth, v.videoHeight);
    if (readyRef.current && !busyRef.current && !v.paused && !v.ended) {
      busyRef.current = true;
      createImageBitmap(v)
        .then((bitmap) =>
          send(
            { type: "detect", id: ++reqRef.current, bitmap, conf: Math.min(WORKER_CONF, confRef.current), iou: cfgRef.current.defaults.iou, hair: rulesRef.current.includes("loose") ? "live" : undefined },
            [bitmap],
          ),
        )
        .catch(() => {
          busyRef.current = false;
        });
    }
  }, [drawFrame, send]);

  const clearDetections = useCallback(() => {
    staleRef.current = reqRef.current;
    busyRef.current = false;
    rawRef.current = [];
    shownRef.current = [];
    peopleRef.current = [];
    trackerRef.current.reset();
    setView(EMPTY_VIEW);
    setPerf({ fps: 0, ms: 0, size: "" });
    fpsRef.current = { n: 0, t0: performance.now(), ms: 0 };
  }, []);

  const stopSource = useCallback(
    (logIt = true) => {
      sourceRef.current++;
      setStarting(false);
      cancelAnimationFrame(rafRef.current);
      const v = videoRef.current;
      const hadStream = !!streamRef.current;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      if (v) {
        v.pause();
        v.srcObject = null;
        v.removeAttribute("src");
        v.load();
      }
      if (videoUrlRef.current) {
        URL.revokeObjectURL(videoUrlRef.current);
        videoUrlRef.current = null;
      }
      if (hadStream && logIt) addLog({ kind: "info", text: "Camera stopped" });
      setActive(false);
      setPaused(false);
      clearDetections();
    },
    [addLog, clearDetections],
  );

  const startCamera = useCallback(
    async (deviceId?: string) => {
      setNotice(null);
      if (!navigator.mediaDevices?.getUserMedia) {
        setNotice("This browser cannot open a camera here. Camera access needs HTTPS (or localhost) and a modern browser.");
        return;
      }
      stopSource(false);
      const token = sourceRef.current;
      let stream: MediaStream | null = null;
      setStarting(true);
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: deviceId
            ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
            : { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
        });
        // the visitor may have switched to Image or Video while the permission prompt was open
        if (token !== sourceRef.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const v = videoRef.current!;
        v.srcObject = stream;
        v.muted = true;
        await v.play();
        if (token !== sourceRef.current) return; // stopSource already released this stream
        const track = stream.getVideoTracks()[0];
        track?.addEventListener("ended", () => {
          if (token !== sourceRef.current) return;
          stopSource();
          setNotice("The camera was disconnected or its permission was removed.");
        });
        const label = track?.label || "Camera";
        setCamLabel(label);
        const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
        if (token !== sourceRef.current) return;
        camIdsRef.current = devices.map((d) => d.deviceId);
        camIdxRef.current = Math.max(0, camIdsRef.current.indexOf(track?.getSettings().deviceId ?? ""));
        setCamCount(devices.length);
        setStarting(false);
        setActive(true);
        clearDetections();
        addLog({ kind: "info", text: `Camera started · ${label}` });
        rafRef.current = requestAnimationFrame(tick);
      } catch (err) {
        stream?.getTracks().forEach((t) => t.stop());
        if (token !== sourceRef.current) return;
        streamRef.current = null;
        setStarting(false);
        const name = (err as DOMException)?.name;
        setNotice(
          name === "NotAllowedError"
            ? "Camera permission was denied. Allow camera access in the address bar and try again."
            : name === "NotFoundError" || name === "OverconstrainedError"
              ? "No camera was found on this device."
              : name === "NotReadableError"
                ? "The camera is being used by another app. Close it and try again."
                : `Could not start the camera (${name || (err as Error).message}).`,
        );
      }
    },
    [addLog, clearDetections, stopSource, tick],
  );

  const switchCamera = useCallback(() => {
    const ids = camIdsRef.current;
    if (ids.length < 2) return;
    camIdxRef.current = (camIdxRef.current + 1) % ids.length;
    void startCamera(ids[camIdxRef.current]);
  }, [startCamera]);

  const openVideo = useCallback(
    async (file: File) => {
      setNotice(null);
      stopSource(false);
      const token = sourceRef.current;
      const v = videoRef.current!;
      const url = URL.createObjectURL(file);
      videoUrlRef.current = url;
      v.src = url;
      v.loop = true;
      v.muted = true;
      try {
        await v.play();
      } catch {
        if (token !== sourceRef.current) return;
        setNotice("This video format can't be played by your browser. Try an MP4 (H.264) or WebM file.");
        return;
      }
      if (token !== sourceRef.current) return;
      setCamLabel(file.name);
      setActive(true);
      clearDetections();
      addLog({ kind: "info", text: `Video opened · ${file.name}` });
      rafRef.current = requestAnimationFrame(tick);
    },
    [addLog, clearDetections, stopSource, tick],
  );

  const togglePause = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setPaused(false);
    } else {
      v.pause();
      setPaused(true);
    }
  }, []);

  const openImage = useCallback(
    async (file: File) => {
      setNotice(null);
      const token = ++sourceRef.current;
      try {
        const bmp = await createImageBitmap(file);
        if (token !== sourceRef.current) {
          bmp.close();
          return;
        }
        imageRef.current?.close();
        imageRef.current = bmp;
        dimsRef.current = { w: bmp.width, h: bmp.height };
        clearDetections();
        setHasImage(true);
        setCamLabel(file.name);
        addLog({ kind: "info", text: `Image analysed · ${file.name}` });
        requestAnimationFrame(() => drawFrame(bmp, bmp.width, bmp.height));
        freshImageRef.current = true;
        await detectImage();
      } catch {
        if (token !== sourceRef.current) return;
        setNotice("That file could not be read as an image.");
      }
    },
    [addLog, clearDetections, detectImage, drawFrame],
  );

  const changeMode = useCallback(
    (m: Mode) => {
      if (m === modeRef.current) return;
      stopSource();
      setNotice(null);
      setCamLabel("");
      modeRef.current = m;
      setMode(m);
      history.replaceState(null, "", `#${m}`);
      if (m === "image") {
        if (imageRef.current) {
          setCamLabel("image");
          freshImageRef.current = false;
          requestAnimationFrame(() => {
            redrawImage();
            void detectImage();
          });
        }
      }
    },
    [detectImage, redrawImage, stopSource],
  );

  // re-filter instantly when the slider or rules change
  useEffect(() => {
    if (!rawRef.current.length && !peopleRef.current.length) return;
    process(rawRef.current, false);
    if (modeRef.current === "image") redrawImage();
  }, [conf, rules, process, redrawImage]);

  // ------------------------------------------------------------- actions
  const snapshot = () => {
    canvasRef.current?.toBlob((b) => b && download(`hygienelens-${stamp()}.png`, b), "image/png");
  };

  const exportCSV = () => {
    const backend = model.status === "ready" ? model.info.backend : "none";
    const csv = toCSV(log, { source: mode, model: modelName, backend });
    download(`hygienelens-session-${stamp()}.csv`, new Blob([csv], { type: "text/csv" }));
  };

  const runBench = async () => {
    if (model.status !== "ready") return;
    const v = videoRef.current;
    let src: ImageBitmap | null = null;
    if (mode === "image" && imageRef.current) src = await createImageBitmap(imageRef.current);
    else if (v && v.readyState >= 2 && v.videoWidth) src = await createImageBitmap(v);
    if (!src) {
      const blank = new OffscreenCanvas(1280, 720);
      src = await createImageBitmap(blank);
    }
    busyRef.current = true;
    setBenching(true);
    setBench({ median: 0, p90: 0, runs: 0, backend: model.info.backend });
    send({ type: "bench", bitmap: src, runs: 30 }, [src]);
  };

  const copyBench = async () => {
    if (!bench) return;
    const snippet = JSON.stringify({ browserLatencyMs: Number(bench.median.toFixed(1)), browserLatencyBackend: bench.backend, browserLatencyDevice: "a laptop" }, null, 2);
    try {
      await navigator.clipboard.writeText(snippet);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setNotice(snippet);
    }
  };

  // ------------------------------------------------------------- derived
  const labels = model.status === "ready" ? model.info.labels : cfg.classes.map(canonical);
  const classList = useMemo(() => {
    const set = Array.from(new Set(hairReady ? [...labels, "loose_hair"] : labels));
    const rank = (c: string) => (ROW_ORDER.includes(c) ? ROW_ORDER.indexOf(c) : 50);
    return set.sort((a, b) => rank(a) - rank(b));
  }, [labels, hairReady]);
  const ruleSupported = (r: RuleId) => (r === "loose" && hairReady) || labels.includes(RULES[r].violation) || RULES[r].ok.some((c) => labels.includes(c));
  const firstBad = view.people.find((p) => p.verdict === "violation");
  const unknownRules = RULE_IDS.filter((r) => view.people.some((p) => p.unknown.includes(r)));
  const perRule = RULE_IDS.map((r) => ({ r, n: log.filter((l) => l.kind === "violation" && l.rule === r).length }));
  const hasSource = mode === "image" ? hasImage : active;
  const eventCount = log.filter((l) => l.kind !== "info").length;
  const inputSize = model.status === "ready" ? model.info.inputSize : cfg.inputSize;

  const statusPill = (() => {
    switch (model.status) {
      case "loading":
        return { cls: "loading", text: `Loading model${model.progress !== undefined ? ` · ${Math.round(model.progress * 100)}%` : "…"}` };
      case "ready":
        return { cls: "", text: `Model loaded · ${model.info.backend === "webgpu" ? "WebGPU" : "WASM"}` };
      case "missing":
        return { cls: "warn", text: "No model deployed" };
      case "error":
        return { cls: "err", text: "Model error" };
    }
  })();

  const modelInput = (
    <input
      id="model-file"
      type="file"
      accept=".onnx"
      className="sr-only"
      onChange={(e) => {
        const f = e.target.files?.[0];
        if (f) void loadModel({ file: f });
        e.target.value = "";
      }}
    />
  );

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (!f) return;
    if (f.name.toLowerCase().endsWith(".onnx")) void loadModel({ file: f });
    else if (f.type.startsWith("image/")) {
      if (modeRef.current !== "image") changeMode("image");
      void openImage(f);
    } else if (f.type.startsWith("video/")) {
      if (modeRef.current !== "video") changeMode("video");
      void openVideo(f);
    }
  };

  // ------------------------------------------------------------- render
  return (
    <div className="app">
      <header className="appbar">
        <div className="appbar-inner">
          <a href={withBase("/")} className="brand">
            <LogoMark size={30} corners={false} />
            <span className="brand-name" style={{ fontSize: 18 }}>
              HygieneLens
            </span>
          </a>
          <span className="vsep" />
          <h1>Live detector</h1>
          <div className="seg" role="group" aria-label="Input source">
            {(["webcam", "image", "video"] as Mode[]).map((m) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => changeMode(m)}>
                {m === "webcam" ? "Webcam" : m === "image" ? "Image" : "Video file"}
              </button>
            ))}
          </div>
          <div style={{ marginLeft: "auto", display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            <span className={`pill status-pill ${statusPill.cls}`} role="status">
              <span className="dot" />
              {statusPill.text}
            </span>
            <button type="button" className="btn btn-outline" onClick={exportCSV}>
              <DownloadIcon />
              Export CSV
            </button>
          </div>
        </div>
      </header>

      <main className="workspace">
        {/* -------- camera column */}
        <section className="cam-col" aria-label="Camera">
          <div className="viewer">
            <div className="cam-head mono">
              <span>
                <span className="rec" style={{ background: hasSource && !paused ? "#F43F5E" : "#56645F" }} />
                {mode === "webcam"
                  ? active
                    ? `LIVE · ${camLabel}`
                    : "CAMERA OFF"
                  : mode === "video"
                    ? active
                      ? `${paused ? "PAUSED" : "PLAYING"} · ${camLabel}`
                      : "NO VIDEO"
                    : hasImage
                      ? `IMAGE · ${camLabel}`
                      : "NO IMAGE"}
              </span>
              <span>
                {mode !== "image" && perf.fps ? `${perf.fps.toFixed(0)} FPS · ` : ""}
                {perf.ms ? `${perf.ms.toFixed(0)} ms / frame · ` : ""}
                {perf.size || `${inputSize}×${inputSize}`}
              </span>
            </div>
            <div
              className={`stage${drag ? " drag" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDrag(true);
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={onDrop}
            >
              <canvas
                ref={canvasRef}
                style={{ display: hasSource ? "block" : "none" }}
                aria-label="Camera frame with detections drawn on it"
              />
              {!hasSource && (
                <div className="stage-empty">
                  {mode === "webcam" ? <VideoIcon size={34} /> : mode === "image" ? <ImageIcon size={34} /> : <PlayIcon size={30} />}
                  <h2>
                    {mode === "webcam" ? "Start the camera" : mode === "image" ? "Drop an image here" : "Choose a video file"}
                  </h2>
                  <p>
                    {mode === "webcam"
                      ? "Point it at a prep station. Frames are processed in this tab and are never uploaded."
                      : mode === "image"
                        ? "A CCTV still or a photo of kitchen staff. JPG, PNG or WebP. The image stays on your device."
                        : "A recorded clip from a kitchen camera. It plays in a loop and is analysed frame by frame."}
                  </p>
                  <div className="row">
                    {mode === "webcam" && (
                      <button type="button" className="btn btn-teal" onClick={() => void startCamera()} disabled={starting}>
                        <VideoIcon />
                        {starting ? "Waiting for camera…" : "Start camera"}
                      </button>
                    )}
                    {mode === "image" && (
                      <label className="btn btn-teal" htmlFor="image-file">
                        <UploadIcon />
                        Choose image
                      </label>
                    )}
                    {mode === "video" && (
                      <label className="btn btn-teal" htmlFor="video-file">
                        <UploadIcon />
                        Choose video
                      </label>
                    )}
                  </div>
                  {model.status === "loading" && (
                    <>
                      <div className="progress" aria-hidden>
                        <div style={{ width: `${Math.round((model.progress ?? 0.05) * 100)}%` }} />
                      </div>
                      <p style={{ marginTop: 8, fontSize: 12 }} className="mono">
                        downloading model…
                      </p>
                    </>
                  )}
                  {model.status === "missing" && (
                    <p style={{ marginTop: 18, color: "#FDBA74" }}>
                      No trained model is deployed yet, so nothing will be detected. Load a <code>.onnx</code> file from your computer
                      in the Model panel, or drop one here.
                    </p>
                  )}
                </div>
              )}
              {hasSource && view.people.length > 0 && view.people.length <= 3 && (
                <div className="staff-tags" aria-hidden>
                  {view.people.map((p) => (
                    <div key={p.id} className={p.verdict === "violation" ? "bad" : p.verdict === "unknown" ? "unknown" : ""}>
                      {p.label.toUpperCase()} ·{" "}
                      {p.active.length ? p.active.map((r) => RULES[r].eventLabel.toUpperCase()).join(" + ") : p.verdict === "compliant" ? "COMPLIANT" : `${p.unknown.map((r) => RULES[r].label.toUpperCase()).join(" + ")} NOT SEEN`}
                    </div>
                  ))}
                </div>
              )}
              <video ref={videoRef} playsInline muted style={{ display: "none" }} />
            </div>
          </div>

          {notice && (
            <div className="alert bad" role="alert" style={{ marginTop: 0 }}>
              <AlertIcon style={{ flexShrink: 0, marginTop: 1, color: "#C2410C" }} />
              <div style={{ flex: 1, whiteSpace: "pre-wrap" }}>{notice}</div>
              <button type="button" className="linkish" onClick={() => setNotice(null)}>
                dismiss
              </button>
            </div>
          )}

          <div className="card toolbar">
            {mode === "webcam" &&
              (active ? (
                <button type="button" className="btn btn-red" onClick={() => stopSource()}>
                  <StopIcon />
                  Stop camera
                </button>
              ) : (
                <button type="button" className="btn btn-teal" onClick={() => void startCamera()} disabled={starting}>
                  <VideoIcon />
                  {starting ? "Waiting for camera…" : "Start camera"}
                </button>
              ))}
            {mode === "image" && (
              <label className="btn btn-teal" htmlFor="image-file">
                <UploadIcon />
                {hasImage ? "Another image" : "Choose image"}
              </label>
            )}
            {mode === "video" && (
              <>
                <label className="btn btn-teal" htmlFor="video-file">
                  <UploadIcon />
                  {active ? "Another video" : "Choose video"}
                </label>
                {active && (
                  <button type="button" className="btn btn-outline" onClick={togglePause}>
                    {paused ? <PlayIcon /> : <PauseIcon />}
                    {paused ? "Play" : "Pause"}
                  </button>
                )}
              </>
            )}
            <button type="button" className="btn btn-outline" onClick={snapshot} disabled={!hasSource}>
              <CameraIcon />
              Snapshot
            </button>
            {mode === "webcam" && (
              <button
                type="button"
                className="btn btn-outline"
                onClick={switchCamera}
                disabled={!active || camCount < 2}
                title={camCount < 2 ? "Only one camera found" : undefined}
              >
                <SwitchIcon />
                Switch camera
              </button>
            )}
            <div className="conf">
              <label htmlFor="conf">Confidence</label>
              <input
                id="conf"
                type="range"
                min={5}
                max={95}
                value={Math.round(conf * 100)}
                onChange={(e) => setConf(Number(e.target.value) / 100)}
              />
              <span className="chip">{conf.toFixed(2)}</span>
            </div>
            <input
              id="image-file"
              type="file"
              accept="image/*"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void openImage(f);
                e.target.value = "";
              }}
            />
            <input
              id="video-file"
              type="file"
              accept="video/*"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void openVideo(f);
                e.target.value = "";
              }}
            />
          </div>
        </section>

        {/* -------- side panel */}
        <aside className="side" aria-label="Results">
          <div className="card panel" aria-live="polite">
            <div className="kicker">CURRENT FRAME</div>
            <div className="big-count">
              <b>{hasSource ? `${view.compliant} / ${view.total}` : "– / –"}</b>
              <span>staff compliant</span>
            </div>
            <div className="bar">
              {view.total > 0 && (
                <>
                  <div style={{ width: `${(view.compliant / view.total) * 100}%`, background: "#0F766E" }} />
                  <div style={{ width: `${(view.violating / view.total) * 100}%`, background: "#FB923C" }} />
                  <div style={{ width: `${(view.unknown / view.total) * 100}%`, background: "#B8C4C0" }} />
                </>
              )}
            </div>
            {!hasSource ? (
              <div className="alert idle">Start the camera, or load an image or video, to begin.</div>
            ) : rules.length === 0 ? (
              <div className="alert idle">No rules are selected. Tick at least one rule below.</div>
            ) : firstBad ? (
              <div className="alert bad">
                <AlertIcon style={{ flexShrink: 0, marginTop: 1, color: "#C2410C" }} />
                <div>
                  <strong>{firstBad.label}:</strong> {RULES[firstBad.active[0]].alert}
                  {view.people.filter((p) => p.active.length).length > 1 &&
                    ` (+${view.people.filter((p) => p.active.length).length - 1} more)`}
                </div>
              </div>
            ) : view.unknown > 0 ? (
              <div className="alert idle">
                <div>
                  <strong>Can&apos;t tell yet for {view.unknown} of {view.total}:</strong> no clear view of {list(unknownRules)}. Not counted as
                  compliant or as a violation.
                </div>
              </div>
            ) : view.total > 0 ? (
              <div className="alert good">
                <CheckIcon style={{ flexShrink: 0, marginTop: 2, color: "#0F766E" }} />
                <div>Every selected rule was seen to be met for all detected staff.</div>
              </div>
            ) : (
              <div className="alert idle">No staff detected in this frame.</div>
            )}
            {hasSource && view.people.length > 0 && (
              <ul className="staff-list">
                {view.people.map((p) => (
                  <li key={p.id}>
                    <b>{p.label}</b>
                    <span className={p.verdict}>
                      {p.verdict === "violation"
                        ? p.active.map((r) => RULES[r].eventLabel).join(", ")
                        : p.verdict === "compliant"
                          ? "Compliant"
                          : `Not seen: ${p.unknown.map((r) => RULES[r].label.toLowerCase()).join(", ")}`}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="card panel">
            <h2>Detections</h2>
            <div className="det-list">
              {classList.map((c) => (
                <div key={c}>
                  <span className="sw" style={{ background: c === "loose_hair" ? LOOSE_SIDE_COLOR : SIDE_COLOR[kindOf(c)] }} />
                  {displayName(c)}
                  <span className="n">{view.counts[c] ?? 0}</span>
                </div>
              ))}
            </div>
            <div className="rules">
              <div className="h">Rules checked per person</div>
              <div className="opts">
                {RULE_IDS.map((r) => (
                  <label key={r} title={ruleSupported(r) ? undefined : "This model has no classes for this rule"}>
                    <input
                      type="checkbox"
                      checked={rules.includes(r)}
                      disabled={!ruleSupported(r)}
                      onChange={(e) => setRules((rs) => (e.target.checked ? [...rs, r] : rs.filter((x) => x !== r)))}
                    />
                    {RULES[r].label}
                  </label>
                ))}
              </div>
              <p className="note">
                {mode === "image"
                  ? "A single image is judged as it is. A hairnet or any chef hat counts as hair covered. A lot of hair hanging out of it is marked separately, in pink."
                  : `A violation is raised once it appears in ${cfg.smoothing.minHits} of the last ${cfg.smoothing.window} frames, so one-frame flicker never triggers an alert.`}
              </p>
              <label className="sound">
                <input
                  type="checkbox"
                  checked={sound}
                  onChange={(e) => {
                    // browsers only allow audio that starts from a click
                    if (e.target.checked) {
                      audioRef.current ??= new AudioContext();
                      void audioRef.current.resume();
                      beep(audioRef.current);
                    }
                    setSound(e.target.checked);
                  }}
                />
                Beep on a new violation
              </label>
            </div>
          </div>

          <div className="card panel">
            <div className="log-head">
              <h2>Session log</h2>
              <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }}>
                {eventCount} event{eventCount === 1 ? "" : "s"} ·{" "}
                <button type="button" className="linkish" onClick={() => setLog([])}>
                  clear
                </button>
              </span>
            </div>
            {eventCount > 0 && (
              <div className="tally">
                {perRule.map(({ r, n }) => (
                  <span key={r}>
                    {RULES[r].eventLabel} <b>{n}</b>
                  </span>
                ))}
              </div>
            )}
            <div className="log">
              {log.length === 0 && <div style={{ color: "var(--muted)" }}>Nothing logged yet.</div>}
              {log.slice(0, 200).map((e, i) => (
                <div key={`${e.time.getTime()}-${i}`}>
                  <span className="t">{time(e.time)}</span>
                  <span className={e.kind}>{e.text}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="card panel">
            <h2>Model &amp; runtime</h2>
            <dl className="kv">
              <dt>Model</dt>
              <dd>{modelName || "–"}</dd>
              <dt>Backend</dt>
              <dd>
                {model.status === "ready"
                  ? model.info.backend === "webgpu"
                    ? "WebGPU"
                    : `WASM · ${model.info.threads} thread${model.info.threads === 1 ? "" : "s"}`
                  : "–"}
              </dd>
              <dt>Output</dt>
              <dd>{model.status === "ready" ? `${model.info.format} [${model.info.outputDims.join("×")}]` : "–"}</dd>
              <dt>Class names</dt>
              <dd>{model.status === "ready" ? (model.info.fromMetadata ? "from ONNX metadata" : "from model.json") : "–"}</dd>
              <dt>Load time</dt>
              <dd>
                {model.status === "ready"
                  ? `${(model.info.loadMs / 1000).toFixed(1)} s · ${(model.info.modelBytes / 1e6).toFixed(1)} MB`
                  : "–"}
              </dd>
            </dl>
            <div className="runtime-row">
              <label htmlFor="backend" className="sr-only">
                Backend
              </label>
              <select
                id="backend"
                value={backendPref}
                onChange={(e) => {
                  const b = e.target.value as BackendPref;
                  setBackendPref(b);
                  if (model.status !== "missing") void loadModel({ backend: b });
                }}
              >
                <option value="auto">Auto (WebGPU → WASM)</option>
                <option value="webgpu">Prefer WebGPU</option>
                <option value="wasm">WASM only</option>
              </select>
              <button type="button" className="btn btn-outline" onClick={() => void runBench()} disabled={model.status !== "ready" || benching}>
                {benching ? "Running…" : "Benchmark"}
              </button>
              <label className="btn btn-outline" htmlFor="model-file">
                Load .onnx
              </label>
              {modelInput}
            </div>
            {bench && bench.runs > 0 && (
              <p className="note">
                Median <b>{bench.median.toFixed(1)} ms</b> · p90 {bench.p90.toFixed(1)} ms over {bench.runs} runs ({bench.backend.toUpperCase()}).{" "}
                <button type="button" className="linkish" onClick={() => void copyBench()}>
                  {copied ? "copied" : "copy for metrics.json"}
                </button>
              </p>
            )}
            {model.status === "ready" && model.info.fallbackReason && (
              <p className="note warn">Using WASM: {model.info.fallbackReason}.</p>
            )}
            {model.status === "ready" && model.info.backend === "wasm" && !model.info.isolated && (
              <p className="note">Not cross-origin isolated, so WASM runs single-threaded. The included vercel.json fixes this.</p>
            )}
            {model.status === "missing" && (
              <p className="note warn">
                {model.url.replace(BASE_PATH, "")} was not found. Train with the notebook, then add the file to <code>public/models/</code>,
                or load one from disk to try it now.
              </p>
            )}
            {model.status === "error" && <p className="note warn">{model.message}</p>}
            {hairError && <p className="note warn">Loose hair is not checked: its model could not be loaded ({hairError}).</p>}
            {model.status === "ready" && !hairError && rules.some((r) => !ruleSupported(r)) && (
              <p className="note warn">This model has no classes for some selected rules.</p>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}
