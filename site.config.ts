// Everything personal lives here. Edit these values; the pages update.
export const site = {
  name: "HygieneLens",
  tagline: "Real-time food-safety compliance detection that runs entirely in the browser.",
  author: "MD. Atif Hassan Saumik",
  // Replace the placeholder links with your own. While they contain "your-username", the site hides them.
  githubUrl: "https://github.com/your-username/hygienelens",
  notebookUrl: "https://github.com/your-username/hygienelens/blob/main/training/train_hygienelens.ipynb",
  portfolioUrl: "",
  linkedinUrl: "",
  // Optional: put a short screen recording at public/demo.mp4 and set this to "/demo.mp4".
  demoVideo: "",
  siteUrl: "https://hygienelens.vercel.app",
  year: 2027,
  version: "v0.4",
  license: "AGPL-3.0",
  // Datasets the deployed model was trained on. CC BY needs this credit to stay visible.
  datasets: [
    {
      name: "Kitchen Hygiene Gear (Al Ashrafi & Badawood, 2025)",
      url: "https://zenodo.org/records/16329852",
      license: "CC BY 4.0",
    },
    {
      name: "Open Images V7 (1,350 photos of cooks and hats)",
      url: "https://storage.googleapis.com/openimages/web/index.html",
      license: "CC BY 2.0",
    },
    {
      name: "Hair model: MediaPipe selfie multiclass (Google)",
      url: "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass",
      license: "Apache 2.0",
    },
  ],
} as const;
