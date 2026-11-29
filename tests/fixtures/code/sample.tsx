// Greeting components used as a chunker fixture.
import React from "react";

type Props = { name: string };

export class Greeter extends React.Component<Props> {
  greet(): string {
    return `Hello, ${this.props.name}`;
  }

  render() {
    return <h1 className="greeting">{this.greet()}</h1>;
  }
}

export function App() {
  return <Greeter name="world" />;
}
