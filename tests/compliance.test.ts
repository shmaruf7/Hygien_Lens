import { describe, expect, it } from "vitest";
import { canonical, kindOf } from "../src/lib/classes";
import { ComplianceTracker, groupPeople, resolveConflicts } from "../src/lib/compliance";
import { toCSV } from "../src/lib/csv";
import { HAIR_SIZE, hairCrop, measureLooseHair } from "../src/lib/hair";
import { decode, letterboxParams, mergePasses } from "../src/lib/postprocess";
import type { Detection } from "../src/lib/types";

const det = (label: string, x1: number, y1: number, x2: number, y2: number): Detection => ({ label, x1, y1, x2, y2, score: 0.9, cls: 0 });
const people = (...d: Detection[]) => groupPeople(d, false, 1280, 720);
const HAIRNET = det("hairnet", 100, 80, 160, 110);
const NO_HAIRNET = det("no_hairnet", 100, 80, 160, 110);
const GLOVES = det("gloves", 100, 300, 140, 340);
const MASK = det("mask", 105, 115, 155, 145);

describe("verdicts", () => {
  it("does not call a person compliant when the selected rules were never seen", () => {
    const s = new ComplianceTracker(1, 1).update(people(MASK), ["hairnet", "gloves"]);
    expect(s).toMatchObject({ compliant: 0, violating: 0, unknown: 1, total: 1 });
    expect(s.people[0].unknown).toEqual(["hairnet", "gloves"]);
  });
  it("needs evidence for every selected rule", () => {
    const t = new ComplianceTracker(1, 1);
    expect(t.update(people(HAIRNET), ["hairnet", "gloves"]).people[0].verdict).toBe("unknown");
    expect(t.update(people(HAIRNET, GLOVES), ["hairnet", "gloves"]).people[0].verdict).toBe("compliant");
    expect(t.update(people(NO_HAIRNET, GLOVES), ["hairnet", "gloves"]).people[0].verdict).toBe("violation");
  });
});

describe("hair cover", () => {
  const CHEF_HAT = det("chef_hat", 100, 60, 160, 110);
  const box = { x1: 90, y1: 110, x2: 170, y2: 200 };
  const withHair = (tooMuch: boolean) => ({ ...HAIRNET, loose: { amount: tooMuch ? 0.8 : 0.02, tooMuch, box } });
  it("accepts a hairnet or any chef hat", () => {
    for (const d of [HAIRNET, CHEF_HAT]) expect(new ComplianceTracker(1, 1).update(people(d), ["hairnet"]).compliant).toBe(1);
    for (const name of ["Chef Hat", "toque", "skull cap"]) expect(kindOf(canonical(name))).toBe("ok");
  });
  it("reads a hairnet and a chef hat on one head as one item", () => {
    expect(mergePasses([CHEF_HAT, { ...HAIRNET, score: 0.5, y1: 62 }], 0.45)).toEqual([CHEF_HAT]);
  });
  it("marks a lot of loose hair on its own, not as a missing cover", () => {
    const s = new ComplianceTracker(1, 1).update(people(withHair(true)), ["hairnet", "loose"]);
    expect(s.people[0].active).toEqual(["loose"]);
    expect(s.events.map((e) => e.rule)).toEqual(["loose"]);
    expect(new ComplianceTracker(1, 1).update(people(withHair(false)), ["hairnet", "loose"]).compliant).toBe(1);
  });
  it("does not hold a person back when the hair was not measured", () => {
    expect(new ComplianceTracker(1, 1).update(people(HAIRNET), ["hairnet", "loose"]).compliant).toBe(1);
    expect(new ComplianceTracker(1, 1).update(people(HAIRNET), ["loose"]).unknown).toBe(1);
  });
});

describe("loose hair measurement", () => {
  const head = { x1: 300, y1: 200, x2: 400, y2: 300 };
  const paint = (...boxes: { x1: number; y1: number; x2: number; y2: number }[]) => {
    const { x, y, side } = hairCrop(head);
    const m = new Uint8Array(HAIR_SIZE * HAIR_SIZE);
    for (let i = 0; i < m.length; i++) {
      const px = x + (((i % HAIR_SIZE) + 0.5) * side) / HAIR_SIZE;
      const py = y + ((Math.floor(i / HAIR_SIZE) + 0.5) * side) / HAIR_SIZE;
      if (boxes.some((b) => px > b.x1 && px < b.x2 && py > b.y1 && py < b.y2)) m[i] = 1;
    }
    return m;
  };
  const long = { x1: 300, y1: 290, x2: 330, y2: 415 };
  it("adds up the hair below the cover in head widths", () => {
    const r = measureLooseHair(paint(long), head, [], 1000, 1000);
    expect(r.amount).toBeCloseTo(0.3, 1); // 30 × 100 px on a 100 px head
    expect(r.box.y2).toBeCloseTo(415, -1);
  });
  it("ignores hair under the cover, hair of a neighbour and hair not joined to the head", () => {
    expect(measureLooseHair(paint({ x1: 300, y1: 200, x2: 400, y2: 310 }), head, [], 1000, 1000).amount).toBe(0);
    expect(measureLooseHair(paint(long), head, [{ x1: 290, y1: 301, x2: 340, y2: 380 }], 1000, 1000).amount).toBeLessThan(0.02);
    expect(measureLooseHair(paint({ x1: 420, y1: 380, x2: 480, y2: 450 }), head, [], 1000, 1000).amount).toBe(0);
  });
});

describe("people", () => {
  it("counts a person with nothing recognised on them as unknown", () => {
    const s = new ComplianceTracker(1, 1).update(groupPeople([det("person", 0, 0, 100, 300)], true, 1280, 720), ["hairnet"]);
    expect(s).toMatchObject({ total: 1, unknown: 1, compliant: 0 });
  });
  it("gives a head to the person whose top it is at when two people overlap", () => {
    const back = det("person", 90, 60, 260, 600);
    const front = det("person", 100, 200, 250, 640);
    const g = groupPeople([back, front, det("no_hairnet", 150, 200, 200, 250), det("hairnet", 150, 60, 200, 100)], true, 1280, 720);
    expect(g.map((p) => p.status.hairnet)).toEqual(["ok", "violation"]);
  });
  it("drops an empty second box around the head and shoulders of one person", () => {
    const whole = det("person", 90, 60, 260, 600);
    const bust = det("person", 95, 62, 250, 300);
    const behind = det("person", 200, 200, 255, 400);
    const g = groupPeople([whole, bust, behind, det("hairnet", 150, 60, 200, 100)], true, 1280, 720);
    expect(g.map((p) => p.box)).toEqual([whole, behind]);
  });
  it("still reports an item when its person was missed", () => {
    const g = groupPeople([det("person", 600, 100, 700, 500), NO_HAIRNET], true, 1280, 720);
    expect(g).toHaveLength(2);
    expect(g[1].status.hairnet).toBe("violation");
  });
});

describe("contradicting boxes", () => {
  it("keeps the more confident of two opposite labels on one hand, but not on two hands", () => {
    const bare = { ...det("no_gloves", 102, 300, 142, 340), score: 0.4 };
    const otherHand = { ...det("no_gloves", 200, 300, 240, 340), score: 0.4 };
    expect(resolveConflicts([GLOVES, bare, otherHand])).toEqual([GLOVES, otherHand]);
  });
});

describe("smoothing", () => {
  it("raises a violation once, only after minHits frames", () => {
    const t = new ComplianceTracker(12, 7);
    const events = Array.from({ length: 20 }, (_, i) => t.update(people(NO_HAIRNET), ["hairnet"], i * 50).events.length);
    expect(events.slice(0, 6).every((n) => n === 0)).toBe(true);
    expect(events[6]).toBe(1);
    expect(events.reduce((a, b) => a + b)).toBe(1);
  });
  it("does not count a settings change as a frame, so no event is lost", () => {
    const t = new ComplianceTracker(12, 7);
    for (let i = 0; i < 4; i++) t.update(people(NO_HAIRNET), ["hairnet"], i * 50);
    for (let i = 0; i < 10; i++) expect(t.summarize(["hairnet"]).people[0].active).toEqual([]);
    let events = 0;
    for (let i = 4; i < 12; i++) events += t.update(people(NO_HAIRNET), ["hairnet"], i * 50).events.length;
    expect(events).toBe(1);
  });
  it("logs when a violation is resolved", () => {
    const t = new ComplianceTracker(12, 7);
    for (let i = 0; i < 10; i++) t.update(people(NO_HAIRNET), ["hairnet"], i * 50);
    const kinds: string[] = [];
    for (let i = 10; i < 30; i++) kinds.push(...t.update(people(HAIRNET), ["hairnet"], i * 50).events.map((e) => e.kind));
    expect(kinds).toEqual(["resolved"]);
  });
});

describe("model output", () => {
  const lb = letterboxParams(1280, 720, 640);
  it("can shape the input like the picture instead of a padded square", () => {
    expect(letterboxParams(1280, 720, 640, true)).toMatchObject({ inW: 640, inH: 384, padX: 0, padY: 12, scale: 0.5 });
    expect(letterboxParams(360, 645, 960, true)).toMatchObject({ inW: 544, inH: 960 });
  });
  it("maps end-to-end boxes back to image pixels", () => {
    const d = decode(new Float32Array([100, 240, 200, 340, 0.8, 1]), [1, 1, 6], ["gloves", "hairnet"], lb, { conf: 0.5, iou: 0.5, format: "auto" });
    expect(d).toHaveLength(1);
    expect(d[0]).toMatchObject({ label: "hairnet", x1: 200, y1: 200, x2: 400, y2: 400 });
  });
});

describe("several passes over one image", () => {
  it("keeps one box per item and prefers the more confident label", () => {
    const weak = { ...det("no_hairnet", 104, 82, 158, 112), score: 0.3 };
    const inside = { ...det("hairnet", 110, 85, 130, 100), score: 0.5 };
    expect(mergePasses([weak, HAIRNET, inside, GLOVES], 0.45)).toEqual([HAIRNET, GLOVES]);
  });
  it("does not merge people who overlap", () => {
    const front = det("person", 100, 100, 200, 500);
    const behind = det("person", 160, 90, 230, 300);
    expect(mergePasses([front, behind], 0.45)).toHaveLength(2);
  });
});

describe("CSV", () => {
  it("cannot smuggle a formula into a spreadsheet and opens as UTF-8", () => {
    const csv = toCSV([{ time: new Date(0), text: "a, b", kind: "info" }], { source: "image", model: "=cmd()", backend: "wasm" });
    expect(csv.startsWith("\uFEFF")).toBe(true);
    expect(csv).toContain(",'=cmd(),");
    expect(csv).toContain('"a, b"');
  });
});
