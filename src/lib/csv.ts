export interface LogEntry {
  time: Date;
  text: string;
  kind: "info" | "violation" | "resolved";
  staff?: string;
  rule?: string;
  /** input mode when the entry was logged */
  source?: string;
}

// A leading = + - @ would be run as a formula by Excel and Sheets (file names can contain anything).
const safe = (v: string) => (/^[=+\-@\t\r]/.test(v) ? `'${v}` : v);
const esc = (v: string) => (/[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);

export function toCSV(entries: LogEntry[], ctx: { source: string; model: string; backend: string }) {
  const header = ["timestamp", "local_time", "kind", "event", "staff", "rule", "source", "model", "backend"];
  const rows = [...entries]
    .sort((a, b) => a.time.getTime() - b.time.getTime())
    .map((e) =>
      [
        e.time.toISOString(),
        e.time.toLocaleTimeString([], { hour12: false }),
        e.kind,
        e.text,
        e.staff ?? "",
        e.rule ?? "",
        e.source ?? ctx.source,
        ctx.model,
        ctx.backend,
      ]
        .map(String)
        .map(safe)
        .map(esc)
        .join(","),
    );
  // The byte-order mark makes Excel read the file as UTF-8.
  return "\uFEFF" + [header.join(","), ...rows].join("\r\n");
}

export function download(name: string, data: Blob) {
  const url = URL.createObjectURL(data);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const stamp = () => new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
