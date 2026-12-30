import type { Metadata, Viewport } from "next";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/space-grotesk/500.css";
import "@fontsource/space-grotesk/600.css";
import "@fontsource/space-grotesk/700.css";
import "@fontsource/jetbrains-mono/500.css";
import "./globals.css";
import { site } from "../../site.config";

export const metadata: Metadata = {
  metadataBase: new URL(site.siteUrl),
  title: { default: `${site.name}: in-browser kitchen hygiene detection`, template: `%s · ${site.name}` },
  description:
    "Detects hairnets, chef hats, gloves and masks on kitchen staff from a webcam or image, using a YOLO model that runs entirely in your browser with ONNX Runtime Web. No server, no uploads.",
  authors: [{ name: site.author }],
  openGraph: {
    title: `${site.name}: food-safety compliance, checked frame by frame`,
    description: "A YOLO model running in the browser with ONNX Runtime Web (WebGPU with WASM fallback).",
    type: "website",
  },
};

export const viewport: Viewport = { themeColor: "#F6F7F4", width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
