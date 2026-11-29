"use client";

// Auth switch. Sign-in is OFF by default (owner's choice, 2026-11-29): every visitor is treated as signed in,
// predictions are open to all, and paper trading is hidden. Set NEXT_PUBLIC_AUTH=clerk (plus the Clerk keys,
// and SENSEI_AUTH=clerk on the API) to turn Clerk back on; the Clerk code paths are unchanged.
import * as Clerk from "@clerk/nextjs";
import type { ReactNode } from "react";

export const AUTH_ENABLED = process.env.NEXT_PUBLIC_AUTH === "clerk";

const anonymous = {
  isLoaded: true,
  isSignedIn: true,
  userId: "anonymous",
  getToken: async () => "anonymous",
};

export const useAuth = (AUTH_ENABLED ? Clerk.useAuth : () => anonymous) as typeof Clerk.useAuth;

export const SignInButton = (AUTH_ENABLED
  ? Clerk.SignInButton
  : ({ children }: { children?: ReactNode }) => <>{children}</>) as typeof Clerk.SignInButton;

export const UserButton = (AUTH_ENABLED ? Clerk.UserButton : () => null) as typeof Clerk.UserButton;

export function AuthProvider({ children, ...props }: { children: ReactNode } & Record<string, unknown>) {
  if (!AUTH_ENABLED) return <>{children}</>;
  return <Clerk.ClerkProvider {...props}>{children}</Clerk.ClerkProvider>;
}
