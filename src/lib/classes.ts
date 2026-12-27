// Class names differ between datasets ("glove", "Gloves", "with_gloves"...).
// Everything is mapped onto one canonical vocabulary before any rule runs,
// so a Roboflow export works without renaming its classes.

export type RuleId = "hairnet" | "gloves" | "mask";
export type ClassKind = "ok" | "violation" | "person" | "other";

export interface RuleDef {
  id: RuleId;
  label: string;
  ok: string;
  violation: string;
  region: "head" | "hands";
  eventLabel: string;
  alert: string;
}

export const RULES: Record<RuleId, RuleDef> = {
  hairnet: {
    id: "hairnet",
    label: "Hairnet",
    ok: "hairnet",
    violation: "no_hairnet",
    region: "head",
    eventLabel: "No hairnet",
    alert: "hair not covered, no hairnet detected.",
  },
  gloves: {
    id: "gloves",
    label: "Gloves",
    ok: "gloves",
    violation: "no_gloves",
    region: "hands",
    eventLabel: "No gloves",
    alert: "bare hands detected, gloves missing.",
  },
  mask: {
    id: "mask",
    label: "Mask",
    ok: "mask",
    violation: "no_mask",
    region: "head",
    eventLabel: "No mask",
    alert: "mask missing or worn incorrectly.",
  },
};

export const RULE_IDS: RuleId[] = ["hairnet", "gloves", "mask"];

const ALIASES: Record<string, string> = {
  glove: "gloves",
  gloves: "gloves",
  with_glove: "gloves",
  with_gloves: "gloves",
  gloved_hand: "gloves",
  no_glove: "no_gloves",
  no_gloves: "no_gloves",
  without_glove: "no_gloves",
  without_gloves: "no_gloves",
  bare_hand: "no_gloves",
  bare_hands: "no_gloves",
  hairnet: "hairnet",
  hair_net: "hairnet",
  hairnets: "hairnet",
  with_hairnet: "hairnet",
  no_hairnet: "no_hairnet",
  no_hair_net: "no_hairnet",
  without_hairnet: "no_hairnet",
  mask: "mask",
  masks: "mask",
  face_mask: "mask",
  with_mask: "mask",
  no_mask: "no_mask",
  without_mask: "no_mask",
  incorrect_mask: "no_mask",
  mask_incorrect: "no_mask",
  mask_weared_incorrect: "no_mask",
  improper_mask: "no_mask",
  person: "person",
  people: "person",
  human: "person",
  worker: "person",
  staff: "person",
  chef: "person",
};

export function canonical(name: string): string {
  const key = name.trim().toLowerCase().replace(/[\s\-/]+/g, "_");
  return ALIASES[key] ?? key;
}

export function kindOf(canon: string): ClassKind {
  if (canon === "person") return "person";
  for (const r of RULE_IDS) {
    if (RULES[r].ok === canon) return "ok";
    if (RULES[r].violation === canon) return "violation";
  }
  return "other";
}

export function ruleOf(canon: string): RuleId | null {
  for (const r of RULE_IDS) {
    if (RULES[r].ok === canon || RULES[r].violation === canon) return r;
  }
  return null;
}

export const KIND_COLOR: Record<ClassKind, string> = {
  ok: "#5EEAD4",
  violation: "#FB923C",
  person: "#9FB1AC",
  other: "#C4B5FD",
};
