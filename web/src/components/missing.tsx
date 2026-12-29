import { Link } from "@tanstack/react-router"

export function Missing() {
  return (
    <main className="grid min-h-dvh place-content-center gap-3 text-center">
      <p>This page doesn’t exist.</p>
      <Link to="/" className="focus-outline text-strong underline underline-offset-4">Go to Digit57</Link>
    </main>
  )
}
