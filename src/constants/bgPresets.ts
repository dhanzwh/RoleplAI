export interface BgPreset {
  name: string;
  url: string;
  thumb: string;
  desc: string;
}

export const BG_PRESETS: BgPreset[] = [
  {
    name: "Cozy Anime Room (Night)",
    url: "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?auto=format&fit=crop&w=1920&q=80",
    thumb: "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?auto=format&fit=crop&w=400&q=60",
    desc: "Suasana kamar malam yang tenang dan hangat",
  },
  {
    name: "Cyberpunk Rain City",
    url: "https://images.unsplash.com/photo-1509198397868-475647b2a1e5?auto=format&fit=crop&w=1920&q=80",
    thumb: "https://images.unsplash.com/photo-1509198397868-475647b2a1e5?auto=format&fit=crop&w=400&q=60",
    desc: "Nuansa neon futuristik & hujan malam",
  },
  {
    name: "Fantasy Misty Forest",
    url: "https://images.unsplash.com/photo-1511497584788-87676104235f?auto=format&fit=crop&w=1920&q=80",
    thumb: "https://images.unsplash.com/photo-1511497584788-87676104235f?auto=format&fit=crop&w=400&q=60",
    desc: "Hutan berkabut penuh misteri petualangan",
  },
  {
    name: "Warm Coffee Tavern",
    url: "https://images.unsplash.com/photo-1501339847302-ac426a4a7cbb?auto=format&fit=crop&w=1920&q=80",
    thumb: "https://images.unsplash.com/photo-1501339847302-ac426a4a7cbb?auto=format&fit=crop&w=400&q=60",
    desc: "Kafe kayu klasik tempat istirahat petualang",
  },
  {
    name: "Starry Deep Universe",
    url: "https://images.unsplash.com/photo-1506703719100-a0f3a48c0f86?auto=format&fit=crop&w=1920&q=80",
    thumb: "https://images.unsplash.com/photo-1506703719100-a0f3a48c0f86?auto=format&fit=crop&w=400&q=60",
    desc: "Galaksi dan gugusan bintang tak terbatas",
  },
];

import { parseApiKeys } from "../lib/identityCloak";

export const parseApiKeysCount = (rawKeyString: string | undefined): number => {
  return parseApiKeys(rawKeyString).length;
};
