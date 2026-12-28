import { describe, expect, it } from "vitest";
import { ComplianceTracker, groupPeople, resolveConflicts } from "../src/lib/compliance";
import { toCSV } from "../src/lib/csv";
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
