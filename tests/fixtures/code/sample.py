"""Greeting helpers used as a chunker fixture."""

import os

GREETING = "Hello"


class Greeter:
    """Says hello to one person."""

    def __init__(self, name: str) -> None:
        self.name = name

    def greet(self) -> str:
        return f"{GREETING}, {self.name}"

    # Louder than greet.
    @staticmethod
    def shout(text: str) -> str:
        return text.upper()


def main() -> None:
    print(Greeter(os.getcwd()).greet())
