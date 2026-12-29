/** A chance with one decimal, never rounded up to certainty. */
export function percent(chance: number): string {
  return chance >= 0.9995 ? ">99.9" : (chance * 100).toFixed(1)
}
