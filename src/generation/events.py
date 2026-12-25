"""How the pipeline tells the page what it is doing, without knowing anything about the page."""


class Listener:
    """Does nothing by default. The app overrides the methods it wants to show."""

    def step(self, text: str) -> None:
        """A new stage started, e.g. "Searching your notes"."""

    def text(self, so_far: str) -> None:
        """The answer up to now. It can start again from nothing if the first try failed."""

    def progress(self, done: int, total: int) -> None:
        """How much of a long document has been read."""
