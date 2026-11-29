"use client";

// Sign-in state is read in the browser, so pages that show the top bar can be
// statically rendered and cached (ISR) instead of rendered per request.
import { AUTH_ENABLED, SignInButton, UserButton, useAuth } from "@/lib/auth";

export function AuthButtons() {
  const { isLoaded, isSignedIn } = useAuth();
  if (!AUTH_ENABLED) return null; // sign-in is off on this deployment
  if (!isLoaded) return <span className="inline-block h-8 w-16" aria-hidden />;
  return isSignedIn ? (
    <UserButton appearance={{ elements: { avatarBox: "h-8 w-8" } }} />
  ) : (
    <SignInButton mode="modal">
      <button className="rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-on-accent hover:bg-accent-hover">
        Sign in
      </button>
    </SignInButton>
  );
}
