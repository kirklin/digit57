import { cn } from "cn"

import { percent } from "@/lib/percent"
import type { Result } from "@/lib/recognizer"

const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

/** How likely each of the ten digits is. */
export function Chances({ result }: { result: Result | null }) {
  return (
    <ol className="grid min-h-40 flex-1 grid-cols-10 gap-x-1 px-4 pb-2 tabular-nums sm:gap-x-3">
      {DIGITS.map((digit) => {
        const chance = result?.chances[digit] ?? 0
        const best = result?.digit === digit
        return (
          <li key={digit} className={cn("flex flex-col text-center", best ? "text-brand" : "text-muted-foreground")}>
            <span className="sr-only">{digit}: {percent(chance)}%</span>
            <div aria-hidden className="relative mt-5 flex-1 border-b border-bar">
              <div className={cn("absolute inset-x-0 bottom-0 mx-auto max-w-8", best ? "bg-brand" : "bg-bar")} style={{ height: `${chance * 100}%` }}>
                {chance >= 0.01 && <span className="absolute inset-x-0 bottom-full text-xs leading-5">{percent(chance)}</span>}
              </div>
            </div>
            <span aria-hidden className="leading-8">{digit}</span>
          </li>
        )
      })}
    </ol>
  )
}
