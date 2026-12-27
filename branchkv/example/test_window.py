from .window import Window


def test_window_boundary():
    w = Window(10)
    w.push(5, "join")
    w.push(9, "leave")
    w.push(9, "leave")
    assert w.counts(14) == {"join": 1, "leave": 2}
    assert w.counts(15) == {"leave": 2}
    assert w.counts(19) == {}
