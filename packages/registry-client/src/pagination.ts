/**
 * Async-iterator pagination helpers for the vault-registry paged reads (#443).
 *
 * Consumers used to hand-roll `while (cursor)` loops over each `*_page`
 * method. Each loop had to get the cursor shape, the end-of-list marker and
 * the page size right, and a bad cursor could loop forever. These generators
 * own that logic:
 *
 *   for await (const resource of iterateResources(client)) { ... }
 *
 * Termination:
 *   - the scan ends when the contract reports no next cursor
 *     (`next_cursor` is `None`, or an `IdCursor` of `End`);
 *   - a cursor value seen before throws {@link PaginationGuardError} with
 *     reason `repeatingCursor`, rather than looping;
 *   - `maxPages` and `maxItems` bound a scan that would otherwise run long.
 *     Exceeding either throws, so a truncated scan is never mistaken for a
 *     complete one.
 *
 * Abort: an `AbortSignal` is checked before every page request and before
 * every yielded item. Aborting mid-iteration throws the signal's reason.
 */

import { Client as ContractClient } from "@stellar/stellar-sdk/contract";
import { Networks } from "@stellar/stellar-sdk";
import type { CatalogPage, IdCursor, IdPage, Resource } from "./generated/index.js";
import type { RegistryClientOptions } from "./index.js";

/** Default page size requested from the contract (its cap is 20). */
export const DEFAULT_PAGE_SIZE = 20;

/** Default ceiling on pages fetched in one iteration. */
export const DEFAULT_MAX_PAGES = 1000;

export type PaginationGuardReason = "maxPages" | "maxItems" | "repeatingCursor";

/** Thrown when an iteration breaches a safety guard. */
export class PaginationGuardError extends Error {
  readonly reason: PaginationGuardReason;
  readonly pages: number;
  readonly items: number;

  constructor(reason: PaginationGuardReason, detail: string, pages: number, items: number) {
    super(`Pagination stopped (${reason}): ${detail}`);
    this.name = "PaginationGuardError";
    this.reason = reason;
    this.pages = pages;
    this.items = items;
  }
}

export interface PaginationOptions {
  /** Items requested per page. Capped by the contract at 20. Default 20. */
  pageSize?: number;
  /** Maximum pages to request. Default {@link DEFAULT_MAX_PAGES}. */
  maxPages?: number;
  /** Maximum items to yield. Unbounded when omitted. */
  maxItems?: number;
  /** Cancels the iteration. Checked before each request and each item. */
  signal?: AbortSignal;
}

/** One fetched page, normalized: its items and the cursor for the next page. */
export interface PageStep<T, C> {
  items: readonly T[];
  /** `null` when the scan is complete. */
  next: C | null;
}

/** Turn a cursor into a stable string, so repeats can be detected. */
export type CursorKey<C> = (cursor: C) => string;

function abortError(signal: AbortSignal): unknown {
  return signal.reason ?? Object.assign(new Error("Aborted"), { name: "AbortError" });
}

function assertPositiveInt(name: string, value: number | undefined): void {
  if (value !== undefined && (!Number.isInteger(value) || value < 1)) {
    throw new RangeError(`${name} must be a positive integer; received ${String(value)}.`);
  }
}

/**
 * Generic cursor loop shared by every helper. Each concrete helper supplies a
 * `fetchPage` that performs one contract call and normalizes its result.
 */
export async function* iteratePages<T, C>(
  initial: C,
  fetchPage: (cursor: C, pageSize: number) => Promise<PageStep<T, C>>,
  keyOf: CursorKey<C>,
  options: PaginationOptions = {},
): AsyncGenerator<T, void, undefined> {
  const pageSize = options.pageSize ?? DEFAULT_PAGE_SIZE;
  const maxPages = options.maxPages ?? DEFAULT_MAX_PAGES;
  const { maxItems, signal } = options;
  assertPositiveInt("pageSize", pageSize);
  assertPositiveInt("maxPages", maxPages);
  assertPositiveInt("maxItems", maxItems);

  const seen = new Set<string>();
  let cursor: C | null = initial;
  let pages = 0;
  let items = 0;

  while (cursor !== null) {
    if (signal?.aborted) throw abortError(signal);

    const key = keyOf(cursor);
    if (seen.has(key)) {
      throw new PaginationGuardError(
        "repeatingCursor",
        `cursor ${key} was returned again; the contract is not advancing.`,
        pages,
        items,
      );
    }
    seen.add(key);

    if (pages >= maxPages) {
      throw new PaginationGuardError(
        "maxPages",
        `more than ${maxPages} page(s) requested.`,
        pages,
        items,
      );
    }

    const step = await fetchPage(cursor, pageSize);
    pages += 1;

    for (const item of step.items) {
      if (signal?.aborted) throw abortError(signal);
      if (maxItems !== undefined && items >= maxItems) {
        throw new PaginationGuardError(
          "maxItems",
          `more than ${maxItems} item(s) in the scan.`,
          pages,
          items,
        );
      }
      items += 1;
      yield item;
    }

    cursor = step.next;
  }
}

// ── Catalog-style pages (u32 cursor, Option<u32> next) ──────────────────────

type CatalogPageMethod = (
  args: { cursor: number; limit: number },
  options?: unknown,
) => Promise<{ result: CatalogPage }>;

/** Normalize a contract `Option<u32>`: `None` may arrive as `undefined` or `null`. */
function optionalCursor(value: number | null | undefined): number | null {
  return value === null || value === undefined ? null : Number(value);
}

function catalogHelper(methodName: string) {
  return async function* (
    client: ContractClient | any,
    options: PaginationOptions = {},
  ): AsyncGenerator<Resource, void, undefined> {
    const method = client[methodName] as CatalogPageMethod | undefined;
    if (typeof method !== "function") {
      throw new Error(`The registry client does not expose ${methodName}.`);
    }
    yield* iteratePages<Resource, number>(
      0,
      async (cursor, pageSize) => {
        const tx = await method.call(client, { cursor, limit: pageSize });
        const page = tx.result;
        return { items: page.items, next: optionalCursor(page.next_cursor as number | null) };
      },
      (cursor) => String(cursor),
      options,
    );
  };
}

/** Iterate every resource in the catalog via `list_page`, in catalog order. */
export const iterateResources = catalogHelper("list_page");

/** Iterate every listed resource via `list_listed_page`. */
export const iterateListedResources = catalogHelper("list_listed_page");

// ── Id-cursor pages (IdCursor enum, End marks the end) ─────────────────────

type IdPageMethod<Args> = (args: Args, options?: unknown) => Promise<{ result: IdPage }>;

function idCursorKey(cursor: IdCursor): string {
  return JSON.stringify(cursor, (_key, value) =>
    typeof value === "bigint" ? value.toString() : value,
  );
}

async function* idPageIterator<Args extends Record<string, unknown>>(
  client: ContractClient | any,
  methodName: string,
  baseArgs: Args,
  options: PaginationOptions,
): AsyncGenerator<Resource, void, undefined> {
  const method = client[methodName] as IdPageMethod<Args> | undefined;
  if (typeof method !== "function") {
    throw new Error(`The registry client does not expose ${methodName}.`);
  }
  const start: IdCursor = { tag: "Start", values: undefined };
  yield* iteratePages<Resource, IdCursor>(
    start,
    async (cursor, pageSize) => {
      const tx = await method.call(client, { ...baseArgs, cursor, limit: pageSize });
      const page = tx.result;
      const next = page.next_cursor.tag === "End" ? null : page.next_cursor;
      return { items: page.items, next };
    },
    idCursorKey,
    options,
  );
}

/** Iterate every resource created by `creator` via `list_by_creator_page`. */
export function iterateCreatorResources(
  client: ContractClient | any,
  creator: string,
  options: PaginationOptions = {},
): AsyncGenerator<Resource, void, undefined> {
  return idPageIterator(client, "list_by_creator_page", { creator }, options);
}

/** Iterate every resource carrying `tag` via `list_by_tag_page`. */
export function iterateTagResources(
  client: ContractClient | any,
  tag: string,
  options: PaginationOptions = {},
): AsyncGenerator<Resource, void, undefined> {
  return idPageIterator(client, "list_by_tag_page", { tag }, options);
}

// ── Holder leases (u32 cursor, not in the generated bindings) ──────────────

/** A lease as returned by `list_holder_leases_page`. Field names follow the contract. */
export type HolderLease = Record<string, unknown>;

/**
 * Iterate the active leases held by `holder` via `list_holder_leases_page`.
 *
 * `list_holder_leases_page` exists on the deployed contract but the generated
 * bindings in this package predate it, so the call goes through the dynamic
 * client that {@link getAttestationHash} also uses. Pass the same options you
 * would pass to `createRegistryClient`.
 */
export async function* iterateHolderLeases(
  options: RegistryClientOptions,
  holder: string,
  paging: PaginationOptions = {},
): AsyncGenerator<HolderLease, void, undefined> {
  const client = await ContractClient.from({
    contractId: options.contractId,
    rpcUrl: options.rpcUrl,
    networkPassphrase: options.networkPassphrase ?? Networks.TESTNET,
    publicKey: options.publicKey,
  });
  const method = (client as any).list_holder_leases_page as
    | ((args: { holder: string; cursor: number; limit: number }) => Promise<{
        result: { leases: HolderLease[]; next_cursor: number | null | undefined };
      }>)
    | undefined;
  if (typeof method !== "function") {
    throw new Error("The deployed vault-registry contract does not expose list_holder_leases_page.");
  }
  yield* iteratePages<HolderLease, number>(
    0,
    async (cursor, pageSize) => {
      const tx = await method.call(client, { holder, cursor, limit: pageSize });
      const page = tx.result;
      return { items: page.leases, next: optionalCursor(page.next_cursor) };
    },
    (cursor) => String(cursor),
    paging,
  );
}
