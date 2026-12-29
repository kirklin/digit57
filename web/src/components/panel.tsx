import { cn } from "cn"
import type { ReactNode } from "react"

/** One field of the instrument: a name, sometimes something beside it, and what it shows. */
export function Panel({ title, aside, className, children }: { title: string; aside?: ReactNode; className?: string; children: ReactNode }) {
  return (
    <section className={cn("flex min-w-0 flex-col bg-background", className)}>
      <div className="flex h-10 shrink-0 items-center justify-between gap-2 pr-2 pl-4 text-[13px] max-md:h-11">
        <h2 className="text-muted-foreground">{title}</h2>
        {aside && <div className="flex items-center tabular-nums">{aside}</div>}
      </div>
      {children}
    </section>
  )
}
