import { clerkMiddleware } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";

// No hard route protection: /explore and /stock/* are public (browsing,
// search, confidence scores, charts). The AI recommendation itself is
// gated at the content level (see AiSignalPanel, AiAnalystReport,
// TradeSetupTab) so signed-out visitors see real value before signing in.
// Sign-in is off unless NEXT_PUBLIC_AUTH=clerk (see src/lib/auth.tsx).
export default process.env.NEXT_PUBLIC_AUTH === "clerk" ? clerkMiddleware() : () => NextResponse.next();

export const config = {
  matcher: [
    "/((?!_next|[^?]*\\.(?:html?|css|js(?!on)|jpe?g|webp|png|gif|svg|ttf|woff2?|ico|csv|docx?|xlsx?|zip|webmanifest)).*)",
    "/(api|trpc)(.*)",
  ],
};
