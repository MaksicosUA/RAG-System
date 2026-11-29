// Greeting helpers used as a chunker fixture.
import { readFileSync } from "node:fs";

export interface Named {
  name: string;
}

export class Greeter implements Named {
  constructor(public name: string) {}

  greet(): string {
    return `Hello, ${this.name}`;
  }

  /** Louder than greet. */
  static shout(text: string): string {
    return text.toUpperCase();
  }
}

export type Shout = (text: string) => string;

export function main(): void {
  console.log(new Greeter(readFileSync("name.txt", "utf8")).greet());
}
