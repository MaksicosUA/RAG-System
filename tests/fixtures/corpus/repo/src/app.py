"""Tiny app used as an ingest fixture."""

import os


class UserStore:
    """Keeps users in memory."""

    def __init__(self) -> None:
        self.users: dict[int, str] = {}

    def get_user_by_id(self, user_id: int) -> str | None:
        return self.users.get(user_id)


def main() -> None:
    print(os.getcwd())
