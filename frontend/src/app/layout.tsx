import type { Metadata } from "next";
import { Bricolage_Grotesque, IBM_Plex_Sans } from "next/font/google";
import { ClerkProvider } from "@clerk/nextjs";
import "./globals.css";

const plex = IBM_Plex_Sans({
  variable: "--font-plex",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

const bricolage = Bricolage_Grotesque({
  variable: "--font-bricolage",
  subsets: ["latin"],
  weight: ["500", "700", "800"],
});

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"
  ),
  title: {
    default: "Sensei: NSE stock setups with a public track record",
    template: "%s",
  },
  description:
    "Weekly and monthly setups for NSE stocks. Every call is logged before the outcome and scored in public.",
  openGraph: {
    title: "Sensei",
    description: "NSE stock setups, logged before the outcome and scored in public.",
    siteName: "Sensei",
    type: "website",
  },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <ClerkProvider
      // Load Clerk's UI bundle only when a sign-in modal or user menu is shown,
      // not on every page view (about 260 KB and ~1 s of mobile CPU).
      prefetchUI={false}
      appearance={{
        variables: {
          colorPrimary: "#f0b43c",
          colorBackground: "#16291f",
        },
      }}
    >
      <html
        lang="en"
        suppressHydrationWarning
        className={`${plex.variable} ${bricolage.variable} h-full antialiased`}
      >
        <body className="min-h-full flex flex-col bg-background text-foreground">
          {children}
        </body>
      </html>
    </ClerkProvider>
  );
}
