"""Regression for the gremlinpython 3.8 Graph.traversal removal.

The first Apt 328084 watchdog response was HTTP 500:
AttributeError: Graph object has no attribute traversal.
"""
from pathlib import Path


def test_constructor_uses_anonymous_traversal():
    text = Path(__file__).with_name("trajectoryGraph.py").read_text()
    start = text.index("def __init__")
    body = text[start:text.index("def addDetection")]
    assert "self.g = traversal().withRemote(self.connection)" in body
    assert "self.graph.traversal()" not in body
    assert "JANUS_ADDR is unset" in body


if __name__ == "__main__":
    test_constructor_uses_anonymous_traversal()
    print("gremlin_source_regression_passed")
