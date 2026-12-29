import { useEffect, useRef } from "react"

import { SIDE } from "@/lib/recognizer"

/** The image as the model sees it, one square per pixel. */
export function Seen({ image }: { image: Uint8Array | undefined }) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const context = canvas.current?.getContext("2d")
    if (!context) return
    const pixels = context.createImageData(SIDE, SIDE)
    image?.forEach((ink, i) => { pixels.data[i * 4 + 3] = ink })
    context.putImageData(pixels, 0, 0)
  }, [image])

  return (
    <canvas
      ref={canvas}
      width={SIDE}
      height={SIDE}
      role="img"
      aria-label="The digit as the model sees it"
      className="aspect-square w-full [image-rendering:pixelated] dark:invert"
    />
  )
}
