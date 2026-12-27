export function LogoMark({ size = 34, inverted = false, corners = true }: { size?: number; inverted?: boolean; corners?: boolean }) {
  const bg = inverted ? "#F6F7F4" : "#0E1B1A";
  const lens = inverted ? "#0F766E" : "#5EEAD4";
  return (
    <svg width={size} height={size} viewBox="0 0 34 34" aria-hidden="true">
      <rect width="34" height="34" rx="9" fill={bg} />
      <circle cx="17" cy="17" r="8.5" fill="none" stroke={lens} strokeWidth="2.2" />
      <circle cx="17" cy="17" r="3" fill={lens} />
      {corners && !inverted && (
        <path
          d="M6 11V7.5A1.5 1.5 0 0 1 7.5 6H11M23 6h3.5A1.5 1.5 0 0 1 28 7.5V11M28 23v3.5a1.5 1.5 0 0 1-1.5 1.5H23M11 28H7.5A1.5 1.5 0 0 1 6 26.5V23"
          fill="none"
          stroke="#F6F7F4"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}
