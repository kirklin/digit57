import { createFileRoute } from "@tanstack/react-router"
import { useEffect, useMemo, useState } from "react"

import start from "@/assets/digit57.wasm?init"
import { Chances } from "@/components/chances"
import { Copy } from "@/components/copy"
import { Pad } from "@/components/pad"
import { Panel } from "@/components/panel"
import { Seen } from "@/components/seen"
import { Button } from "@/components/ui/button"
import { Weights } from "@/components/weights"
import { KEY } from "@/lib/key"
import { percent } from "@/lib/percent"
import { connect, imports, type Recognize } from "@/lib/recognizer"
import { sample } from "@/lib/sample"
import type { Stroke } from "@/lib/strokes"

export const Route = createFileRoute("/")({ component: Home })

/** How long it takes to write the sample, in milliseconds. */
const WRITING = 1600

function Home() {
  const [recognize, setRecognize] = useState<Recognize | null>(null)
  const [failed, setFailed] = useState(false)
  const [written, setWritten] = useState<Stroke[]>([])
  // How much of the sample is written, or null once it has made way for the visitor.
  const [progress, setProgress] = useState<number | null>(0)

  useEffect(() => {
    start(imports).then(connect).then((recognize) => setRecognize(() => recognize), () => setFailed(true))
  }, [])

  useEffect(() => {
    if (!recognize) return
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches
    const begin = performance.now()
    let frame = requestAnimationFrame(function write(now) {
      const next = still ? 1 : Math.min(Math.max((now - begin) / WRITING, 0), 1)
      setProgress((progress) => (progress === null ? null : next))
      if (next < 1) frame = requestAnimationFrame(write)
    })
    return () => cancelAnimationFrame(frame)
  }, [recognize])

  const strokes = useMemo(() => (progress === null ? written : sample(progress)), [progress, written])
  const result = useMemo(() => (recognize && strokes.length > 0 ? recognize(strokes) : null), [recognize, strokes])

  function change(next: (strokes: Stroke[]) => Stroke[]) {
    setProgress(null)
    setWritten(next)
  }

  return (
    <main className="mx-auto max-w-[68rem] px-4 py-8 md:px-6 md:py-10">
      <header className="mb-8 grid gap-x-4 gap-y-3 md:grid-cols-[24.5rem_1fr] md:items-baseline">
        <h1 className="text-4xl font-medium tracking-tight text-strong">Digit57</h1>
        <p className="max-w-[78ch] text-[15px] leading-6 text-pretty">
          A 57-byte model that recognizes handwritten digits. Each byte expands into ten weights, one per digit.
          It classifies 94.08% of the 10,000 MNIST test images correctly.
        </p>
      </header>

      {failed && <p role="alert" className="mb-4 text-brand">Couldn’t load the model. Reload the page to try again.</p>}

      <div className="grid grid-cols-2 gap-px border bg-border md:grid-cols-[24.5rem_12.5rem_1fr]">
        <Panel
          title="Draw a digit"
          className="max-md:col-span-2 md:row-span-2"
          aside={
            <>
              <Button disabled={written.length === 0} onClick={() => change((strokes) => strokes.slice(0, -1))}>Undo</Button>
              <Button disabled={strokes.length === 0} onClick={() => change(() => [])}>Clear</Button>
            </>
          }
        >
          <Pad strokes={strokes} onChange={change} />
        </Panel>

        <Panel title="Input, 28 × 28">
          <div className="px-4 pb-4">
            <div className="bg-muted"><Seen image={result?.image} /></div>
          </div>
        </Panel>

        <Panel
          title="Prediction"
          aside={result && <span className="pr-2 text-strong">{percent(result.chances[result.digit]!)}%</span>}
        >
          <output
            aria-live={progress === null ? "polite" : "off"}
            className="grid flex-1 place-content-center pb-4 text-[7.5rem] leading-none font-medium text-brand md:text-[10rem]"
          >
            {result?.digit}
          </output>
        </Panel>

        <Panel title="Probability, %" className="col-span-2">
          <Chances result={result} />
        </Panel>

        <Panel title="Weights, 57 bytes" className="col-span-full" aside={<Copy text={KEY} />}>
          <Weights evidence={result?.evidence} />
        </Panel>
      </div>
    </main>
  )
}
