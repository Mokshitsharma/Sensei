// Server side of the auth switch (see src/lib/auth.tsx). Off by default: a fixed anonymous user.
import { auth as clerkAuth } from "@clerk/nextjs/server";

export const AUTH_ENABLED = process.env.NEXT_PUBLIC_AUTH === "clerk";

type ClerkAuth = Awaited<ReturnType<typeof clerkAuth>>;

export async function auth(): Promise<ClerkAuth> {
  if (AUTH_ENABLED) return clerkAuth();
  return { userId: "anonymous", getToken: async () => "anonymous" } as unknown as ClerkAuth;
}
