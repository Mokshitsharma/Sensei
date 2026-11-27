"use client";

// Sign-in state is read in the browser, so pages that show the top bar can be
// statically rendered and cached (ISR) instead of rendered per request.
import { SignInButton, UserButton, useAuth } from "@clerk/nextjs";

export function AuthButtons() {
  const { isLoaded, isSignedIn } = useAuth();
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
