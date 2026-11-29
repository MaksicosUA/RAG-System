// Greeting helpers used as a chunker fixture.
import { readFileSync } from "node:fs";

const GREETING = "Hello";

export class Greeter {
  constructor(name) {
    this.name = name;
  }

  greet() {
    return `${GREETING}, ${this.name}`;
  }

  /** Louder than greet. */
  static shout(text) {
    return text.toUpperCase();
  }
}

export function main() {
  console.log(new Greeter(readFileSync("name.txt", "utf8")).greet());
}

const double = (x) => x * 2;
