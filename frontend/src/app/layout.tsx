import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { ClerkProvider } from "@clerk/nextjs";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"
  ),
  title: {
    default: "Sensei AI",
    template: "%s",
  },
  description:
    "AI-powered market intelligence for Indian equities — price prediction, technical analysis, news sentiment, and trade setups.",
  openGraph: {
    title: "Sensei AI",
    description: "AI-powered market intelligence for Indian equities.",
    siteName: "Sensei AI",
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
          colorPrimary: "#a3e635",
          colorBackground: "#171717",
        },
      }}
    >
      <html
        lang="en"
        suppressHydrationWarning
        className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      >
        <body className="min-h-full flex flex-col bg-background text-foreground">
          {children}
        </body>
      </html>
    </ClerkProvider>
  );
}
