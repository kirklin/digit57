import { Button as ButtonPrimitive } from "@ui-sdk/react/button"
import { cn } from "cn"
import type { ComponentProps } from "react"

/** A quiet button for the head of a panel. */
export function Button({ className, ...props }: ComponentProps<typeof ButtonPrimitive>) {
  return (
    <ButtonPrimitive
      className={cn(
        "focus-outline inline-flex h-7 shrink-0 items-center px-2 text-[13px] whitespace-nowrap text-strong transition-colors select-none hover:bg-muted disabled:pointer-events-none disabled:text-muted-foreground disabled:opacity-60 max-md:h-9 max-md:px-3",
        className
      )}
      {...props}
    />
  )
}
