"""Charts in answers: the LLM writes the data, and the app draws the picture.

LLMs are bad at drawing with text characters. So the prompt asks for a small
JSON block, which is checked here before anything is drawn.
"""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, ValidationError

_CHART_BLOCK = re.compile(r"```chart\s*\n(.*?)```", re.DOTALL)
# Models sometimes cite inside the data, e.g. ["Jan", 5] [2], which isn't valid JSON.
_CITATION_AFTER_POINT = re.compile(r"(?<=\])\s*\[\d+\](?=\s*[,\]])")

CHART_INSTRUCTIONS = (
    "To draw a chart, write only the data, in exactly this form, and the app will draw it:\n"
    "```chart\n"
    '{"type": "bar", "title": "Sales", "x_label": "Month", "y_label": "Units", '
    '"points": [["Jan", 5], ["Feb", 7]]}\n'
    "```\n"
    'The type is "bar", "line" or "scatter". The y-axis starts at 0. Only if the user asks for another '
    'range, add "y_min" or "y_max" with a number. There are no other options, so if the user wants '
    "something else changed, such as colors, say the app can't do that. "
    'Never draw with text characters or images, and '
    "never invent points. Put citations in a sentence outside the block."
)


class Chart(BaseModel):
    type: Literal["bar", "line", "scatter"]
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    y_min: FiniteFloat | None = None
    y_max: FiniteFloat | None = None
    points: Annotated[list[tuple[FiniteFloat | str, FiniteFloat]], Field(min_length=1, max_length=200)]

    def y_range(self) -> tuple[float, float | None]:
        """Where the y-axis starts and ends (None = automatic). No point is ever cut off."""
        values = [y for _, y in self.points]
        # Bars are compared by length, so they must always start at 0.
        start = 0 if self.y_min is None or self.type == "bar" else self.y_min
        end = None if self.y_max is None else max(self.y_max, 0, *values)
        return min(start, *values), end


def split_charts(answer: str) -> list[str | Chart]:
    """Cut an answer into text and charts, in order. A bad chart block stays as text."""
    parts: list[str | Chart] = []
    position = 0
    for match in _CHART_BLOCK.finditer(answer):
        try:
            chart = Chart.model_validate_json(_CITATION_AFTER_POINT.sub("", match.group(1)))
        except ValidationError:
            continue
        parts += [answer[position : match.start()], chart]
        position = match.end()
    parts.append(answer[position:])
    return [part for part in parts if isinstance(part, Chart) or part.strip()]
