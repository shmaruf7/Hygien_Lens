import type { Metadata } from "next";
import Detector from "@/components/detector/Detector";

export const metadata: Metadata = {
  title: "Live detector",
  description: "Run the HygieneLens model on your webcam, an image or a video file. Everything stays in your browser.",
};

export default function DetectorPage() {
  return <Detector />;
}
