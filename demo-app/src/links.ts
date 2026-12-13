// One display name for the trained model everywhere a reader sees it. Internal arm ids stay in mono provenance lines.
export const DISPLAY_NAME = "ComicLoc-4B";

// Outbound links shown in the masthead and footer. Keep in sync with the model ID chosen at the 17:00 freeze.
export const LINKS = {
  model: { label: "Model", href: "https://huggingface.co/Sinanxv/comicloc-qwen3-4b-r4-champion" },
  data: { label: "Eval data", href: "https://huggingface.co/datasets/Sinanxv/comicloc-scenes" },
  code: { label: "Code", href: "https://github.com/Sinan53x/halo/tree/work" },
  art: { label: "Pepper&Carrot", href: "https://www.peppercarrot.com" },
} as const;
