import unittest

from src.generation.charts import CHART_INSTRUCTIONS, Chart, split_charts
from src.generation.rag import PROMPT


class ChartsTest(unittest.TestCase):
    def test_text_and_chart_keep_their_order(self):
        parts = split_charts('Before\n```chart\n{"type": "scatter", "points": [["S1", 3.1], [2, 4]]}\n```\nAfter [1]')
        self.assertEqual([type(p) for p in parts], [str, Chart, str])
        self.assertEqual(parts[1].points, [("S1", 3.1), (2.0, 4.0)])

    def test_citations_inside_the_data_are_ignored(self):
        parts = split_charts('```chart\n{"type": "bar", "points": [["S1", 3.1] [2],\n ["S2", 4] [2]\n]}\n```')
        self.assertEqual(parts[0].points, [("S1", 3.1), ("S2", 4.0)])

    def test_bad_blocks_stay_as_text(self):
        for body in ('{"type": "pie", "points": [["a", 1]]}', '{"type": "bar", "points": []}', "not json",
                     '{"type": "bar", "points": [["a", "many"]]}'):
            with self.subTest(body):
                answer = f"```chart\n{body}\n```"
                self.assertEqual(split_charts(answer), [answer])

    def test_the_prompt_example_is_valid_and_reaches_the_model(self):
        self.assertTrue(any(isinstance(p, Chart) for p in split_charts(CHART_INSTRUCTIONS)))
        self.assertIn('{"type": "bar"', PROMPT.format_messages(context="", question="q")[0].content)


class AxisTest(unittest.TestCase):
    def y_range(self, kind="scatter", points=(("a", 2.6), ("b", 3.4)), **limits):
        return Chart(type=kind, points=list(points), **limits).y_range()

    def test_starts_at_zero_unless_asked(self):
        for kind in ("bar", "line", "scatter"):
            self.assertEqual(self.y_range(kind), (0, None))
        self.assertEqual(self.y_range(y_min=0, y_max=4), (0, 4))
        self.assertEqual(self.y_range(y_min=2), (2, None))
        self.assertEqual(self.y_range("bar", y_min=2), (0, None))

    def test_no_point_is_cut_off(self):
        self.assertEqual(self.y_range(y_min=3, y_max=3), (2.6, 3.4))
        self.assertEqual(self.y_range(points=[("a", -5), ("b", 1)]), (-5, None))


if __name__ == "__main__":
    unittest.main()
