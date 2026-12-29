import { useEffect, useState } from "react"

import { Button } from "@/components/ui/button"

export function Copy({ text }: { text: string }) {
  const [status, setStatus] = useState("Copy")

  useEffect(() => {
    if (status === "Copy") return
    const timer = setTimeout(() => setStatus("Copy"), 1500)
    return () => clearTimeout(timer)
  }, [status])

  return (
    <Button onClick={() => navigator.clipboard.writeText(text).then(() => setStatus("Copied"), () => setStatus("Couldn’t copy"))}>
      {status}
    </Button>
  )
}
