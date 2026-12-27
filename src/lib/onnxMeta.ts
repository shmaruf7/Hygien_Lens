// Reads the metadata_props that Ultralytics writes into every exported ONNX
// file (class names, image size, task...). It walks only the top level of the
// ModelProto protobuf, so it is fast even for large models.

export interface OnnxMeta {
  props: Record<string, string>;
  names?: string[];
  imgsz?: number;
  end2end?: boolean;
  /** the model accepts any input size */
  dynamic?: boolean;
}

export function readOnnxMetadata(buf: ArrayBuffer | Uint8Array): OnnxMeta {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const props: Record<string, string> = {};
  const dec = new TextDecoder();
  let pos = 0;

  const varint = (): number => {
    let result = 0;
    let shift = 0;
    for (;;) {
      if (pos >= bytes.length) throw new Error("eof");
      const b = bytes[pos++];
      result += (b & 0x7f) * 2 ** shift;
      if (!(b & 0x80)) return result;
      shift += 7;
    }
  };

  try {
    while (pos < bytes.length) {
      const tag = varint();
      const field = Math.floor(tag / 8);
      const wire = tag & 7;
      if (wire === 0) varint();
      else if (wire === 1) pos += 8;
      else if (wire === 5) pos += 4;
      else if (wire === 2) {
        const len = varint();
        const start = pos;
        pos += len;
        if (field === 14) {
          // StringStringEntryProto { key = 1; value = 2; }
          let key = "";
          let value = "";
          const end = pos;
          pos = start;
          while (pos < end) {
            const t = varint();
            const l = varint();
            const s = dec.decode(bytes.subarray(pos, pos + l));
            pos += l;
            if (t >> 3 === 1) key = s;
            else if (t >> 3 === 2) value = s;
          }
          pos = end;
          if (key) props[key] = value;
        }
      } else break;
    }
  } catch {
    // malformed or truncated: return whatever was read
  }

  const meta: OnnxMeta = { props };
  if (props.names) {
    const entries = [...props.names.matchAll(/(\d+)\s*:\s*['"]([^'"]*)['"]/g)].map((m) => [Number(m[1]), m[2]] as const);
    if (entries.length) {
      const names: string[] = [];
      for (const [i, n] of entries) names[i] = n;
      meta.names = Array.from(names, (n, i) => n ?? `class_${i}`);
    }
  }
  if (props.imgsz) {
    const n = props.imgsz.match(/\d+/);
    if (n) meta.imgsz = Number(n[0]);
  }
  if (props.end2end) meta.end2end = /true/i.test(props.end2end);
  if (props.args) meta.dynamic = /['"]dynamic['"]\s*:\s*true/i.test(props.args);
  return meta;
}
