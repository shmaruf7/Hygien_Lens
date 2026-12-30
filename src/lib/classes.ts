// Class names differ between datasets ("glove", "Gloves", "with_gloves"...).
// Everything is mapped onto one canonical vocabulary before any rule runs,
// so a Roboflow export works without renaming its classes.

export type RuleId = "hairnet" | "loose" | "gloves" | "mask";
export type ClassKind = "ok" | "violation" | "person" | "other";

export interface RuleDef {
  id: RuleId;
  label: string;
  /** classes that show the rule is met */
  ok: string[];
  violation: string;
  region: "head" | "hands";
  eventLabel: string;
  alert: string;
}

export const RULES: Record<RuleId, RuleDef> = {
  hairnet: {
    id: "hairnet",
    label: "Hair cover",
    ok: ["hairnet", "chef_hat"],
    violation: "no_hairnet",
    region: "head",
    eventLabel: "No hair cover",
    alert: "hair not covered, no hairnet or chef hat detected.",
  },
  loose: {
    id: "loose",
    label: "Loose hair",
    ok: [], // measured on each covered head, see hair.ts
    violation: "loose_hair",
    region: "head",
    eventLabel: "Too much hair showing",
    alert: "a lot of hair is hanging out of the hairnet or hat.",
  },
  gloves: {
    id: "gloves",
    label: "Gloves",
    ok: ["gloves"],
    violation: "no_gloves",
    region: "hands",
    eventLabel: "No gloves",
    alert: "bare hands detected, gloves missing.",
  },
  mask: {
    id: "mask",
    label: "Mask",
    ok: ["mask"],
    violation: "no_mask",
    region: "head",
    eventLabel: "No mask",
    alert: "mask missing or worn incorrectly.",
  },
};

export const RULE_IDS: RuleId[] = ["hairnet", "loose", "gloves", "mask"];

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
  chef_hat: "chef_hat",
  chefs_hat: "chef_hat",
  chef_cap: "chef_hat",
  chefhat: "chef_hat",
  toque: "chef_hat",
  skull_cap: "chef_hat",
  no_hairnet: "no_hairnet",
  no_chef_hat: "no_hairnet",
  no_hair_cover: "no_hairnet",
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
    if (RULES[r].ok.includes(canon)) return "ok";
    if (RULES[r].violation === canon) return "violation";
  }
  return "other";
}

export function ruleOf(canon: string): RuleId | null {
  for (const r of RULE_IDS) {
    if (RULES[r].ok.includes(canon) || RULES[r].violation === canon) return r;
  }
  return null;
}

/** Class name as shown to people. */
export function displayName(canon: string): string {
  if (canon === "no_hairnet") return RULES.hairnet.eventLabel;
  if (canon === "loose_hair") return RULES.loose.eventLabel;
  const s = canon.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Hair hanging out has its own colour, so it is not mistaken for a missing hairnet or hat. */
export const LOOSE_COLOR = "#F472B6";

export const KIND_COLOR: Record<ClassKind, string> = {
  ok: "#5EEAD4",
  violation: "#FB923C",
  person: "#9FB1AC",
  other: "#C4B5FD",
};
