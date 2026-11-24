export function getUserById(id: number): string {
  return `user-${id}`;
}

export class HttpServerError extends Error {}
