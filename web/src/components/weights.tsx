import { cn } from "cn"

import { KEY } from "@/lib/key"

/** The bytes of the model in a row, each with a bar for what it says about the prediction. */
export function Weights({ evidence }: { evidence: number[] | undefined }) {
  const most = Math.max(...(evidence ?? []).map(Math.abs))

  return (
    <div className="px-4 pb-4">
      <p className="sr-only">{KEY}</p>
      <ol aria-hidden className="grid grid-cols-19 font-mono text-[15px] text-strong select-none md:grid-cols-57 lg:text-[17px]">
        {[...KEY].map((byte, i) => {
          const share = evidence ? evidence[i]! / most : 0
          return (
            <li key={i} className="text-center">
              <Bar share={share} className="items-end" />
              <span className="block leading-7">{byte}</span>
              <Bar share={-share} className="items-start" against />
            </li>
          )
        })}
      </ol>
      <p className="mt-1 text-[13px] leading-5 text-muted-foreground">
        These bytes are all the model has learned. Bars above a byte support the current prediction, bars below count against it.
      </p>
    </div>
  )
}

function Bar({ share, className, against }: { share: number; className: string; against?: boolean }) {
  return (
    <div className={cn("flex h-9 justify-center", className)}>
      <div className={cn("w-1.5", against ? "bg-bar" : "bg-brand")} style={{ height: `${Math.max(share, 0) * 100}%` }} />
    </div>
  )
}
