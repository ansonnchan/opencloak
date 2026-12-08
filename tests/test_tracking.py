from test_clap import FPS, body

from opencloak.core.tracking import PersonTracker


def test_people_keep_their_ids_as_they_move():
    tr = PersonTracker()
    for i in range(20):
        ids = tr.update(i / FPS, [body(300 + i * 5, 1.0), body(1000 - i * 5, 1.0)])
    assert ids == [0, 1]


def test_ids_follow_people_not_list_order():
    tr = PersonTracker()
    tr.update(0, [body(300, 1.0), body(1000, 1.0)])
    assert tr.update(1 / FPS, [body(1000, 1.0), body(300, 1.0)]) == [1, 0]


def test_brief_dropout_keeps_the_id():
    tr = PersonTracker(timeout_s=1.0)
    tr.update(0, [body(300, 1.0)])
    tr.update(0.5, [])
    assert tr.update(0.6, [body(310, 1.0)]) == [0]


def test_long_absence_gets_a_new_id():
    tr = PersonTracker(timeout_s=1.0)
    tr.update(0, [body(300, 1.0)])
    tr.update(2.0, [])
    assert tr.update(2.1, [body(300, 1.0)]) == [1]


def test_someone_far_away_is_a_new_person():
    tr = PersonTracker()
    tr.update(0, [body(300, 1.0)])
    assert tr.update(1 / FPS, [body(300, 1.0), body(900, 1.0)]) == [0, 1]
