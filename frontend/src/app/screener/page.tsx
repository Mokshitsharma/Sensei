import { permanentRedirect } from "next/navigation";

// Predictions are now precomputed nightly and unlocked per stock and horizon;
// the live screener is replaced by the filters on Explore.
export default function Page() {
  permanentRedirect("/explore");
}
