import { useRef, type PointerEvent } from "react"

import { extend, toPath, type Point, type Stroke } from "@/lib/strokes"

const SIZE = 280
const PEN = 20

/** A square to write in with a mouse, a pen or a finger. */
export function Pad({ strokes, onChange }: { strokes: Stroke[]; onChange: (change: (strokes: Stroke[]) => Stroke[]) => void }) {
  // Only the pointer that began a stroke continues it, so a second finger does not disturb.
  const active = useRef<number>(null)

  function locate(event: PointerEvent<SVGSVGElement>): Point[] {
    const box = event.currentTarget.getBoundingClientRect()
    const events = event.nativeEvent.getCoalescedEvents?.() ?? []
    return (events.length ? events : [event.nativeEvent]).map(({ clientX, clientY }) => [
      (clientX - box.left) / box.width,
      (clientY - box.top) / box.height,
    ])
  }

  function begin(event: PointerEvent<SVGSVGElement>) {
    if (active.current !== null || event.button !== 0) return
    active.current = event.pointerId
    event.currentTarget.setPointerCapture(event.pointerId)
    const points = locate(event)
    onChange((strokes) => [...strokes, extend([], points)])
  }

  function move(event: PointerEvent<SVGSVGElement>) {
    if (active.current !== event.pointerId) return
    const points = locate(event)
    onChange((strokes) => {
      const last = strokes.at(-1)
      return last ? [...strokes.slice(0, -1), extend(last, points)] : strokes
    })
  }

  function end(event: PointerEvent<SVGSVGElement>) {
    if (active.current === event.pointerId) active.current = null
  }

  return (
    <svg
      role="img"
      aria-label="Writing area"
      viewBox={`0 0 ${SIZE} ${SIZE}`}
      className="aspect-square w-full cursor-crosshair touch-none bg-muted text-strong select-none"
      fill="none"
      stroke="currentColor"
      strokeWidth={PEN}
      strokeLinecap="round"
      strokeLinejoin="round"
      onPointerDown={begin}
      onPointerMove={move}
      onPointerUp={end}
      onPointerCancel={end}
    >
      {strokes.map((stroke, i) => <path key={i} d={toPath(stroke, SIZE)} />)}
    </svg>
  )
}
