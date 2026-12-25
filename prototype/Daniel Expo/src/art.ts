/* Bundled clay renders shared by the result, explanation and history views. */
import type { ImageSourcePropType } from "react-native";
import type { ConditionKey, ProductId } from "./data";

export const conditionArt: Record<ConditionKey, ImageSourcePropType> = {
  calculus: require("../assets/conditions/calculus.png"),
  caries: require("../assets/conditions/caries.png"),
  check: require("../assets/conditions/check.png"),
  discolouration: require("../assets/conditions/discolouration.png"),
  hypodontia: require("../assets/conditions/hypodontia.png"),
  normal: require("../assets/conditions/normal.png"),
  ulcer: require("../assets/conditions/ulcer.png"),
};

/* The topbar's tooth mark. */
export const BRAND_TOOTH = `<svg viewBox="0 0 100 110" xmlns="http://www.w3.org/2000/svg"><path fill="#f6f0ea" d="M20 22C18 8 34 2 50 9c16-7 32-1 30 13-2 22-4 34-8 44-3 18-5 36-12 38-7 1-6-22-10-26-4 4-3 27-10 26-7-2-9-20-12-38-4-10-6-22-8-44Z"/></svg>`;

/* Smiley without its eyes, which SmileyFace draws so they can blink. */
export const SMILEY_TOOTH = `<svg viewBox="12 2 76 104" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg"><path fill="#ffffff" d="M20 22C18 8 34 2 50 9c16-7 32-1 30 13-2 22-4 34-8 44-3 18-5 36-12 38-7 1-6-22-10-26-4 4-3 27-10 26-7-2-9-20-12-38-4-10-6-22-8-44Z"/><circle cx="30" cy="47" r="5" fill="#f3b7a0"/><circle cx="70" cy="47" r="5" fill="#f3b7a0"/><path d="M38 46Q50 62 62 46" fill="none" stroke="#171513" stroke-width="4.5" stroke-linecap="round"/></svg>`;

/* Favicon for the web build (same as the web prototype's). */
export const FAVICON = "data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 100 110%27%3E%3Crect width=%27100%27 height=%27110%27 rx=%2724%27 fill=%27%23121110%27/%3E%3Cpath d=%27M28 30C27 20 38 16 50 21c12-5 23-1 22 9-1 16-3 24-6 31-2 13-4 26-9 27-5 1-4-16-7-19-3 3-2 20-7 19-5-1-7-14-9-27-3-7-5-15-6-31Z%27 fill=%27%23f6f0ea%27/%3E%3C/svg%3E";

export function product(kind: ProductId) {
  const k = "#171513", w = "#ffffff", a = "#efbf9f", b = "#4f9f7a";
  // Toothpaste tube, tilted, with a ribbon of paste coming out of the nozzle.
  function tube(stripe: string, leaf = false) {
    return `<g transform="rotate(-30 32 36)">
      <path d="M6 26 H40 L48 30 V40 L40 44 H6 Z" fill="${w}" stroke="${k}" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M10 26 V44" stroke="${k}" stroke-width="2"/>
      <rect x="48" y="31" width="7" height="8" rx="1.5" fill="${k}"/>
      <rect x="16" y="30" width="20" height="10" rx="3" fill="${stripe}"/>
      ${leaf ? `<path d="M22 39 C22 33 28 31 30 31 C30 37 26 39 22 39Z" fill="${b}"/>` : ""}
    </g>
    <path d="M50 14 C56 12 60 16 57 20 C54 23 49 20 52 17" stroke="${b}" stroke-width="4" fill="none" stroke-linecap="round"/>`;
  }
  const art: Record<ProductId, string> = {
    paste: tube(b),
    slsfree: tube("#9cc9a8", true),
    floss: `<rect x="14" y="22" width="34" height="34" rx="10" fill="${w}" stroke="${k}" stroke-width="2.5"/>
      <path d="M14 34 H48" stroke="${k}" stroke-width="2.5"/><rect x="26" y="18" width="10" height="6" rx="2" fill="${k}"/>
      <path d="M31 18 C31 8 44 6 52 12 C58 17 56 28 50 32" stroke="${b}" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      <rect x="20" y="40" width="22" height="8" rx="3" fill="${a}"/>`,
    interdental: `<rect x="6" y="30" width="34" height="10" rx="5" fill="${k}"/><rect x="40" y="33" width="12" height="4" rx="2" fill="${k}"/>
      <g stroke="${b}" stroke-width="2" stroke-linecap="round"><path d="M52 29v12M55 28v14M58 29v12M61 31v8"/></g>`,
    rinse: `<rect x="20" y="16" width="24" height="10" rx="3" fill="${k}"/><path d="M16 26 H48 Q52 26 52 30 V56 Q52 60 48 60 H16 Q12 60 12 56 V30 Q12 26 16 26Z" fill="${w}" stroke="${k}" stroke-width="2.5"/>
      <rect x="12" y="36" width="40" height="14" fill="${a}"/>`,
    straw: `<path d="M16 26 H46 L42 60 H20Z" fill="${w}" stroke="${k}" stroke-width="2.5"/><path d="M18 36 H44 L42 60 H20Z" fill="#7a4b33"/>
      <path d="M36 44 L44 6 H54" stroke="${b}" stroke-width="4" fill="none" stroke-linecap="round"/>`,
    gum: `<rect x="8" y="30" width="24" height="15" rx="7.5" fill="${w}" stroke="${k}" stroke-width="2.5" transform="rotate(-18 20 37)"/>
      <rect x="28" y="38" width="24" height="15" rx="7.5" fill="${w}" stroke="${k}" stroke-width="2.5" transform="rotate(12 40 45)"/>
      <path d="M40 10 C52 8 58 16 56 26 C46 28 38 22 40 10Z" fill="${b}"/><path d="M42 12 L54 24" stroke="${w}" stroke-width="1.5"/>`,
    softbrush: `<rect x="8" y="40" width="44" height="9" rx="4.5" fill="${a}" stroke="${k}" stroke-width="2" transform="rotate(-30 30 44)"/>
      <g transform="rotate(-30 30 44)"><rect x="50" y="38" width="16" height="9" rx="3" fill="${k}"/>
      <g fill="${w}" stroke="${k}" stroke-width=".8"><circle cx="53" cy="33" r="3"/><circle cx="58" cy="32" r="3.2"/><circle cx="63" cy="33" r="3"/></g></g>`,
  };
  return `<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">${art[kind] || ""}</svg>`;
}
