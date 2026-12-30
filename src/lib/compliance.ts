// Turns per-frame detections into per-person compliance verdicts.
//
// 1. Group items into people.
//    - If the model has a "person" class, each item joins the person box that
//      it fits best.
//    - Items without a person box, or all items if the model has no such
//      class, are grouped by geometry: head items (hairnet / mask, with or
//      without) are clustered into heads, a body region is projected below
//      each head, and hand items (gloves / no_gloves) join the head whose
//      region contains them. Leftover hands are paired into their own person.
// 2. Track people across frames with greedy IoU matching.
// 3. Smooth: a rule is only flagged once its violation appears in at least
//    `minHits` of the last `window` frames, and cleared once it falls below
//    half of that. Single-frame flicker never reaches the alert or the log.
// 4. Judge: a person is only "compliant" when every selected rule has positive
//    evidence (e.g. a hairnet or chef hat AND gloves were seen). Missing evidence is
//    "unknown", never a pass and never a violation.
//
// Hair hanging out of a hairnet or chef hat is a rule of its own ("loose"). It is
// measured on the covered head (see hair.ts) and travels with that detection.

import { RULES, RULE_IDS, kindOf, ruleOf, type RuleId } from "./classes";
import { contains, cx, cy, height, ioa, iou, union, width } from "./geometry";
import type { Box, Detection } from "./types";

export type RuleStatus = "ok" | "violation" | "unknown";
export type Verdict = "compliant" | "violation" | "unknown";

export interface Person {
  box: Box;
  items: Detection[];
  status: Record<RuleId, RuleStatus>;
}

const HEAD_RULES = RULE_IDS.filter((r) => RULES[r].region === "head");
const isHead = (d: Detection) => {
  const r = ruleOf(d.label);
  return r !== null && HEAD_RULES.includes(r);
};
const isHand = (d: Detection) => ruleOf(d.label) === "gloves";

function statusOf(items: Detection[]): Record<RuleId, RuleStatus> {
  const s = { hairnet: "unknown", loose: "unknown", gloves: "unknown", mask: "unknown" } as Record<RuleId, RuleStatus>;
  for (const d of items) {
    const r = ruleOf(d.label);
    if (!r) continue;
    if (kindOf(d.label) === "violation") s[r] = "violation";
    else if (s[r] !== "violation") s[r] = "ok";
    if (d.loose && s.loose !== "violation") s.loose = d.loose.tooMuch ? "violation" : "ok";
  }
  return s;
}

function cluster(items: Detection[], near: (group: Box, d: Detection) => boolean): { box: Box; items: Detection[] }[] {
  const groups: { box: Box; items: Detection[] }[] = [];
  for (const d of [...items].sort((a, b) => b.score - a.score)) {
    const g = groups.find((g) => near(g.box, d));
    if (g) {
      g.items.push(d);
      g.box = union(g.box, d);
    } else groups.push({ box: { x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2 }, items: [d] });
  }
  return groups;
}

/**
 * The model can put "gloves" and "no_gloves" on the same hand. Both cannot be
 * true, so where opposite boxes overlap strongly only the more confident stays.
 */
export function resolveConflicts(dets: Detection[]): Detection[] {
  return dets.filter(
    (d) =>
      !dets.some(
        (o) => o.score > d.score && o.label !== d.label && ruleOf(o.label) !== null && ruleOf(o.label) === ruleOf(d.label) && iou(o, d) > 0.5,
      ),
  );
}

/** In close-ups one person can get a second box around only the head and shoulders. */
const isPartOf = (part: Box, whole: Box) =>
  ioa(part, whole) > 0.9 && height(part) < 0.8 * height(whole) && Math.abs(part.y1 - whole.y1) < 0.05 * height(whole);

export function groupPeople(dets: Detection[], usePersonClass: boolean, imgW: number, imgH: number): Person[] {
  if (!usePersonClass) return inferPeople(dets, imgW, imgH);

  const people: Person[] = dets.filter((d) => d.label === "person").map((p) => ({ box: p, items: [], status: statusOf([]) }));
  const loose: Detection[] = [];
  for (const d of dets) {
    if (d.label === "person" || !ruleOf(d.label)) continue;
    const head = isHead(d);
    let best: Person | null = null;
    let bestDist = Infinity;
    for (const p of people) {
      // hands reach out of the person box more often than heads do
      if (ioa(d, p.box) < (head ? 0.5 : 0.3)) continue;
      const w = Math.max(1, width(p.box));
      const h = Math.max(1, height(p.box));
      // Where boxes overlap, a head belongs to the person whose top it is at, and a hand to the nearest body.
      const dx = (cx(d) - cx(p.box)) / w;
      const dy = head ? (d.y1 - p.box.y1) / h : (cy(d) - cy(p.box)) / h;
      const dist = Math.hypot(dx, head ? 3 * dy : dy);
      if (dist < bestDist) {
        bestDist = dist;
        best = p;
      }
    }
    if (best) best.items.push(d);
    else loose.push(d);
  }
  for (const p of people) p.status = statusOf(p.items);
  const real = people.filter((p) => p.items.length || !people.some((o) => o !== p && isPartOf(p.box, o.box)));
  // An item whose person was missed still counts: fall back to the geometric rule for it.
  return [...real, ...inferPeople(loose, imgW, imgH)];
}

/** Groups items into people without person boxes. */
function inferPeople(dets: Detection[], imgW: number, imgH: number): Person[] {
  const heads = cluster(dets.filter(isHead), (g, d) => {
    const w = Math.max(width(g), width(d));
    const h = Math.max(height(g), height(d));
    return Math.abs(cx(g) - cx(d)) < 0.75 * w && Math.abs(cy(g) - cy(d)) < 1.5 * h;
  });
  const people: (Person & { region: Box | null })[] = heads.map((h) => {
    const hw = width(h.box);
    const hh = height(h.box);
    const region = {
      x1: Math.max(0, cx(h.box) - 2.4 * hw),
      x2: Math.min(imgW, cx(h.box) + 2.4 * hw),
      y1: h.box.y1,
      y2: Math.min(imgH, h.box.y2 + 7 * hh),
    };
    return { box: h.box, items: h.items, status: statusOf([]), region };
  });

  const looseHands: Detection[] = [];
  for (const hand of dets.filter(isHand)) {
    const hx = cx(hand);
    const hy = cy(hand);
    let best = -1;
    let bestDist = Infinity;
    people.forEach((p, i) => {
      if (!p.region || !contains(p.region, hx, hy)) return;
      const dist = Math.abs(cx(p.box) - hx);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    });
    if (best >= 0) people[best].items.push(hand);
    else looseHands.push(hand);
  }
  for (const g of cluster(looseHands, (g, d) => {
    const w = Math.max(width(g), width(d));
    const h = Math.max(height(g), height(d));
    return Math.abs(cx(g) - cx(d)) < 4 * w && Math.abs(cy(g) - cy(d)) < 3 * h;
  })) {
    people.push({ box: g.box, items: g.items, status: statusOf([]), region: null });
  }

  return people.map(({ box, items }) => ({ box, items, status: statusOf(items) }));
}

// ---------------------------------------------------------------- tracking

export interface TrackedPerson {
  id: number;
  label: string;
  box: Box;
  status: Record<RuleId, RuleStatus>;
  /** smoothed, rule-enabled violations currently raised for this person */
  active: RuleId[];
  /** selected rules without enough evidence either way */
  unknown: RuleId[];
  verdict: Verdict;
}

export interface ComplianceEvent {
  time: Date;
  kind: "violation" | "resolved";
  rule: RuleId;
  staff: string;
}

export interface FrameSummary {
  people: TrackedPerson[];
  compliant: number;
  violating: number;
  unknown: number;
  total: number;
  events: ComplianceEvent[];
}

interface Track {
  id: number;
  label: string;
  box: Box;
  lastSeen: number;
  status: Record<RuleId, RuleStatus>;
  history: Record<RuleId, RuleStatus>[];
  active: Set<RuleId>;
}

export function staffLabel(n: number) {
  const letter = String.fromCharCode(65 + (n % 26));
  return n < 26 ? letter : `${letter}${Math.floor(n / 26) + 1}`;
}

const count = (t: Track, r: RuleId, s: RuleStatus) => t.history.reduce((n, h) => n + (h[r] === s ? 1 : 0), 0);

export class ComplianceTracker {
  private tracks: Track[] = [];
  private nextId = 0;
  /** ids of the people in the latest frame */
  private current: number[] = [];

  constructor(
    public window = 12,
    public minHits = 7,
    /** drop a track after this long unseen */
    public ttlMs = 2000,
  ) {}

  reset() {
    this.tracks = [];
    this.nextId = 0;
    this.current = [];
  }

  setSmoothing(window: number, minHits: number) {
    this.window = Math.max(1, window);
    this.minHits = Math.min(Math.max(1, minHits), this.window);
  }

  update(people: Person[], rules: RuleId[], now = Date.now()): FrameSummary {
    // --- greedy IoU / centre-distance matching
    const pairs: { t: number; p: number; s: number }[] = [];
    this.tracks.forEach((t, ti) =>
      people.forEach((p, pi) => {
        let s = iou(t.box, p.box);
        if (s < 0.1) {
          const diag = Math.hypot(width(t.box), height(t.box));
          const d = Math.hypot(cx(t.box) - cx(p.box), cy(t.box) - cy(p.box));
          if (d < 0.6 * diag) s = 0.1 * (1 - d / (0.6 * diag)) + 0.001;
          else s = 0;
        }
        if (s > 0) pairs.push({ t: ti, p: pi, s });
      }),
    );
    pairs.sort((a, b) => b.s - a.s);
    const tUsed = new Set<number>();
    const pToT = new Map<number, Track>();
    for (const { t, p } of pairs) {
      if (tUsed.has(t) || pToT.has(p)) continue;
      tUsed.add(t);
      pToT.set(p, this.tracks[t]);
    }

    const events: ComplianceEvent[] = [];
    const time = new Date(now);
    this.current = [];
    const raiseAt = this.minHits;
    const clearBelow = Math.max(1, Math.ceil(this.minHits / 2));

    people.forEach((p, pi) => {
      let t = pToT.get(pi);
      if (!t) {
        const id = this.nextId++;
        t = { id, label: `Staff ${staffLabel(id)}`, box: p.box, lastSeen: now, status: p.status, history: [], active: new Set() };
        this.tracks.push(t);
      }
      t.box = p.box;
      t.lastSeen = now;
      t.status = p.status;
      t.history.push(p.status);
      while (t.history.length > this.window) t.history.shift();

      for (const r of RULE_IDS) {
        const hits = count(t, r, "violation");
        const on = rules.includes(r);
        if (on && !t.active.has(r) && hits >= raiseAt) {
          t.active.add(r);
          events.push({ time, kind: "violation", rule: r, staff: t.label });
        } else if (t.active.has(r) && (hits < clearBelow || !on)) {
          t.active.delete(r);
          if (on) events.push({ time, kind: "resolved", rule: r, staff: t.label });
        }
      }
      this.current.push(t.id);
    });

    this.tracks = this.tracks.filter((t) => now - t.lastSeen < this.ttlMs);
    return { ...this.summarize(rules), events };
  }

  /**
   * Verdicts for the latest frame. Read-only: it does not count as a new frame,
   * so the UI can call it when a setting changes without disturbing the
   * smoothing window or swallowing an event.
   */
  summarize(rules: RuleId[]): FrameSummary {
    const okAt = Math.max(1, Math.ceil(this.minHits / 2));
    const people = this.tracks
      .filter((t) => this.current.includes(t.id))
      .sort((a, b) => a.id - b.id)
      .map((t): TrackedPerson => {
        const active = rules.filter((r) => t.active.has(r));
        const unknown = rules.filter((r) => {
          if (t.active.has(r)) return false;
          // Loose hair can only be measured once a cover is seen, which the hair cover rule already asks for.
          if (r === "loose" && rules.includes("hairnet")) return false;
          const ok = count(t, r, "ok");
          return ok < okAt || ok <= count(t, r, "violation");
        });
        const verdict: Verdict = active.length ? "violation" : unknown.length || !rules.length ? "unknown" : "compliant";
        return { id: t.id, label: t.label, box: t.box, status: t.status, active, unknown, verdict };
      });
    const n = (v: Verdict) => people.filter((p) => p.verdict === v).length;
    return {
      people,
      compliant: n("compliant"),
      violating: n("violation"),
      unknown: n("unknown"),
      total: people.length,
      events: [],
    };
  }
}
