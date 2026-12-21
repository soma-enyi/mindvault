/**
 * Resilient vault-registry client: retry, timeout and RPC failover (#442).
 *
 * `createRegistryClient` targets one static `rpcUrl` with no timeout and no
 * retry, so `server/`, `web/` and `mcp/` each grew their own. This wrapper
 * puts that logic in the SDK once.
 *
 * Retry policy, by phase of a contract call:
 *
 *   - Simulation (building the transaction, which runs the read) is
 *     side-effect free, so it is retried on transient failures: network
 *     errors, timeouts, HTTP 429 and HTTP 5xx. Each retry waits with
 *     exponential backoff. When more than one RPC URL is configured, a
 *     transient failure also moves to the next URL (failover).
 *   - Submission (`signAndSend`) is never retried. A transient failure there
 *     can mean the transaction was already broadcast, so resubmitting could
 *     pay twice. It is rethrown as {@link AmbiguousSubmissionError}, and the
 *     caller must check the transaction's status before trying again.
 *
 * Contract errors (the registry rejecting the call) are never retried.
 */

import { Networks } from "@stellar/stellar-sdk";
import { Client as ContractClient } from "@stellar/stellar-sdk/contract";
import { getNetworkPreset, type StellarDeploymentNetwork } from "./networks.js";
import type { Client } from "./generated/index.js";

export const DEFAULT_TIMEOUT_MS = 15_000;
export const DEFAULT_MAX_RETRIES = 3;
export const DEFAULT_BASE_BACKOFF_MS = 250;
export const DEFAULT_MAX_BACKOFF_MS = 4_000;

/** A simulation attempt exceeded `timeoutMs`. */
export class RpcTimeoutError extends Error {
  readonly timeoutMs: number;
  constructor(timeoutMs: number) {
    super(`Soroban RPC did not respond within ${timeoutMs} ms.`);
    this.name = "RpcTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

/**
 * A submission failed in a way that may have broadcast the transaction. It is
 * not retried. Check the transaction status before resubmitting.
 */
export class AmbiguousSubmissionError extends Error {
  readonly cause: unknown;
  constructor(cause: unknown) {
    super(
      "Transaction submission failed in a way that may have broadcast it. It was not retried; check the transaction status before resubmitting.",
    );
    this.name = "AmbiguousSubmissionError";
    this.cause = cause;
  }
}

export interface RetryEvent {
  /** The contract method being called. */
  method: string;
  /** Retry number, starting at 1. */
  attempt: number;
  /** RPC URL that failed. */
  rpcUrl: string;
  /** Backoff before the next attempt, in ms. */
  delayMs: number;
  error: unknown;
}

export interface FailoverEvent {
  method: string;
  fromUrl: string;
  toUrl: string;
  error: unknown;
}

export interface ResilientRegistryClientOptions {
  /** The deployed vault-registry contract ID (C…). */
  contractId: string;
  /** Deployment network. Sets the passphrase unless `networkPassphrase` is given. */
  network?: StellarDeploymentNetwork;
  /** Explicit passphrase; overrides `network`. */
  networkPassphrase?: string;
  /** One or more Soroban RPC URLs. The first is tried first. */
  rpcUrls: string[];
  /** Per-attempt timeout for simulation calls. Default 15 000 ms. */
  timeoutMs?: number;
  /** Retries after the first attempt. Default 3. Total attempts = maxRetries + 1. */
  maxRetries?: number;
  /** Backoff base and cap in ms. Defaults 250 and 4 000. */
  baseBackoffMs?: number;
  maxBackoffMs?: number;
  /** Optional public key for read-only calls. */
  publicKey?: string;
  /** Telemetry hooks. Exceptions thrown by a hook are ignored. */
  onRetry?: (event: RetryEvent) => void;
  onFailover?: (event: FailoverEvent) => void;
  /** Injectable sleep, for tests. Must reject with the signal's reason if aborted. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

/** Per-call options. `signal` cancels the call, including any pending backoff. */
export interface ResilientCallOptions {
  signal?: AbortSignal;
  [option: string]: unknown;
}

/** Errors that are safe to retry: no answer from the RPC, or a server-side failure. */
export function isTransientError(error: unknown): boolean {
  if (error instanceof RpcTimeoutError) return true;
  if (!(error instanceof Error) && typeof error !== "object") return false;
  const e = error as { name?: string; code?: string | number; status?: number; message?: string };
  if (e.name === "AbortError") return false;
  if (typeof e.status === "number") return e.status === 429 || (e.status >= 500 && e.status <= 599);
  if (typeof e.code === "string" && /^(ECONNRESET|ECONNREFUSED|ETIMEDOUT|EAI_AGAIN|ENOTFOUND)$/.test(e.code)) {
    return true;
  }
  const message = typeof e.message === "string" ? e.message : "";
  // Only explicit HTTP status wording counts, so a contract error code such as
  // "Error(Contract, #500)" is never mistaken for a 5xx response.
  if (/\b(status|HTTP)\D{0,12}(429|5\d\d)\b/i.test(message)) return true;
  return /timed? ?out|timeout|network|fetch failed|socket hang up|rate limit|unavailable/i.test(message);
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? Object.assign(new Error("Aborted"), { name: "AbortError" });
}

const defaultSleep = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortReason(signal));
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortReason(signal!));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });

/** Race a promise against a timeout. The underlying request is not cancelled. */
function withTimeout<T>(promise: Promise<T>, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      fn();
    };
    const timer = setTimeout(() => finish(() => reject(new RpcTimeoutError(timeoutMs))), timeoutMs);
    const onAbort = () => finish(() => reject(abortReason(signal!)));
    signal?.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => finish(() => resolve(value)),
      (error) => finish(() => reject(error)),
    );
  });
}

/** Methods on the generated Client that are plumbing, not contract calls. */
const NON_CONTRACT_MEMBERS = new Set([
  "constructor",
  "txFromJSON",
  "options",
  "spec",
  "rpc",
  "toJSON",
  "signAndSend",
]);

/**
 * Wrap the contract methods of one configured client. Returns the same shape
 * as `Client` (the generated bindings), with the resilience behaviour applied.
 */
export interface ResilientRegistryClient extends Client {
  /** The RPC URL currently in use. */
  readonly activeRpcUrl: string;
}

export async function createResilientRegistryClient(
  options: ResilientRegistryClientOptions,
): Promise<ResilientRegistryClient> {
  if (!options.rpcUrls || options.rpcUrls.length === 0) {
    throw new RangeError("createResilientRegistryClient requires at least one rpcUrl.");
  }
  const rpcUrls = [...options.rpcUrls];
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxRetries = Math.max(0, Math.floor(options.maxRetries ?? DEFAULT_MAX_RETRIES));
  const baseBackoff = options.baseBackoffMs ?? DEFAULT_BASE_BACKOFF_MS;
  const maxBackoff = options.maxBackoffMs ?? DEFAULT_MAX_BACKOFF_MS;
  const sleep = options.sleep ?? defaultSleep;
  const passphrase =
    options.networkPassphrase ??
    (options.network ? getNetworkPreset(options.network).networkPassphrase : Networks.TESTNET);

  const clients = new Map<string, Client>();
  const clientFor = (url: string): Client => {
    let client = clients.get(url);
    if (!client) {
      client = new (ContractClient as unknown as new (o: object) => Client)({
        contractId: options.contractId,
        rpcUrl: url,
        networkPassphrase: passphrase,
        publicKey: options.publicKey,
      });
      clients.set(url, client);
    }
    return client;
  };

  let activeIndex = 0;
  const notify = <T>(hook: ((event: T) => void) | undefined, event: T) => {
    try {
      hook?.(event);
    } catch {
      // A telemetry hook must never change the outcome of a call.
    }
  };

  /** Guard a submission step: never retried, transient failures become ambiguous. */
  const guardTransaction = (tx: any): any => {
    if (!tx || typeof tx.signAndSend !== "function") return tx;
    const original = tx.signAndSend.bind(tx);
    tx.signAndSend = async (sendOptions?: unknown) => {
      try {
        return await original(sendOptions);
      } catch (error) {
        if (isTransientError(error)) throw new AmbiguousSubmissionError(error);
        throw error;
      }
    };
    return tx;
  };

  const invoke = async (method: string, args: unknown, callOptions: ResilientCallOptions = {}) => {
    const { signal, ...methodOptions } = callOptions;
    let attempt = 0;
    for (;;) {
      if (signal?.aborted) throw abortReason(signal);
      const url = rpcUrls[activeIndex]!;
      try {
        const fn = clientFor(url)[method as keyof Client] as unknown as (
          a: unknown,
          o?: unknown,
        ) => Promise<unknown>;
        const tx = await withTimeout(fn.call(clientFor(url), args, methodOptions), timeoutMs, signal);
        return guardTransaction(tx);
      } catch (error) {
        if (!isTransientError(error) || attempt >= maxRetries) throw error;
        attempt += 1;
        const delayMs = Math.min(maxBackoff, baseBackoff * 2 ** (attempt - 1));
        notify(options.onRetry, { method, attempt, rpcUrl: url, delayMs, error });
        if (rpcUrls.length > 1) {
          const next = (activeIndex + 1) % rpcUrls.length;
          notify(options.onFailover, { method, fromUrl: url, toUrl: rpcUrls[next]!, error });
          activeIndex = next;
        }
        await sleep(delayMs, signal);
      }
    }
  };

  // Method names come from the generated Client prototype; the proxy routes
  // each contract method through `invoke` and passes everything else through.
  const primary = clientFor(rpcUrls[0]!);
  const contractMethods = new Set<string>();
  for (let proto = Object.getPrototypeOf(primary); proto && proto !== Object.prototype; proto = Object.getPrototypeOf(proto)) {
    for (const name of Object.getOwnPropertyNames(proto)) {
      if (NON_CONTRACT_MEMBERS.has(name) || name.startsWith("_")) continue;
      const descriptor = Object.getOwnPropertyDescriptor(proto, name);
      if (descriptor && typeof descriptor.value === "function") contractMethods.add(name);
    }
  }

  const wrapper = new Proxy(primary as object, {
    get(target, prop) {
      if (prop === "activeRpcUrl") return rpcUrls[activeIndex];
      if (typeof prop === "string" && contractMethods.has(prop)) {
        return (args: unknown, callOptions?: ResilientCallOptions) => invoke(prop, args, callOptions);
      }
      const value = Reflect.get(target, prop, target);
      return typeof value === "function" ? value.bind(target) : value;
    },
  });

  return wrapper as unknown as ResilientRegistryClient;
}
