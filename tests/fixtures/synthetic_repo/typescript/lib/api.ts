/**
 * Minimal API client for the synthetic TypeScript fixture.
 *
 * Expected by tests/test_analyze_deps_accuracy.py:
 * 1 class (ApiClient) + 3 functions (initApi, fetchJson, handleError).
 */

// Responses are plain JSON objects.

export class ApiClient {
  constructor(private readonly baseUrl: string) {}

  async get(path: string): Promise<Record<string, unknown>> {
    return fetchJson(`${this.baseUrl}${path}`);
  }

  async post(path: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      handleError(res.status);
    }
    return (await res.json()) as Record<string, unknown>;
  }
}

let client: ApiClient | null = null;

/** Create the shared client. */
export function initApi(baseUrl: string): ApiClient {
  client = new ApiClient(baseUrl);
  return client;
}

export async function fetchJson(url: string): Promise<Record<string, unknown>> {
  const res = await fetch(url);
  if (!res.ok) {
    handleError(res.status);
  }
  return (await res.json()) as Record<string, unknown>;
}

/**
 * Turn an HTTP status into an error.
 *
 * @param status - HTTP status code
 */
export function handleError(status: number): never {
  throw new Error(`Request failed with status ${status}`);
}
