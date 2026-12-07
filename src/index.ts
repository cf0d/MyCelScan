import { DurableObject } from "cloudflare:workers";

interface Env {
  MYCELSCAN: DurableObjectNamespace<MycelScanContainer>;
  // Set with: npx wrangler secret put MYCELSCAN_SECRET
  MYCELSCAN_SECRET?: string;
}

const PORT = 8080;
// Torch + model load takes a while on a small instance.
const STARTUP_TIMEOUT_MS = 3 * 60 * 1000;
const POLL_INTERVAL_MS = 500;
// Container sleeps after this much idle time; the next request wakes it (cold start).
const INACTIVITY_TIMEOUT_MS = 30 * 60 * 1000;

export class MycelScanContainer extends DurableObject<Env> {
  private starting: Promise<void> | undefined;

  async fetch(request: Request): Promise<Response> {
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container!.getTcpPort(PORT).fetch(forwarded);
  }

  private async startAndWaitForPort(): Promise<void> {
    const container = this.ctx.container!;
    if (!container.running) {
      const env: Record<string, string> = {};
      if (this.env.MYCELSCAN_SECRET) env.MYCELSCAN_SECRET = this.env.MYCELSCAN_SECRET;
      container.start({
        image: container.images.base,
        instance: "standard-1", // 1/2 vCPU, 4 GiB RAM, 8 GB disk
        enableInternet: false,
        env,
      });
    }
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(PORT);
    const deadline = Date.now() + STARTUP_TIMEOUT_MS;
    while (Date.now() < deadline) {
      try {
        const res = await port.fetch("http://container/healthz");
        if (res.ok) return;
      } catch {
        // Not listening yet.
      }
      await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
    }
    throw new Error("MycelScan container did not become healthy in time");
  }
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    // A single instance, so every visitor shares the same SQLite database and sessions.
    return env.MYCELSCAN.getByName("main").fetch(request);
  },
} satisfies ExportedHandler<Env>;
