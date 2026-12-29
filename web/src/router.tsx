import { createRouter } from "@tanstack/react-router"

import { Missing } from "@/components/missing"
import { routeTree } from "./routeTree.gen"

export function getRouter() {
  return createRouter({ routeTree, defaultNotFoundComponent: Missing })
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof getRouter>
  }
}
