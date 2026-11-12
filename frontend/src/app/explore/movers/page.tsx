import { permanentRedirect } from "next/navigation";

// Movers were live 7-day predictions; Explore now shows day gainers and losers.
export default function Page() {
  permanentRedirect("/explore");
}
