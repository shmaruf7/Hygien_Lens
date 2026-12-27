export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH || "";
export const withBase = (p: string) => (p.startsWith("http") ? p : `${BASE_PATH}${p}`);
