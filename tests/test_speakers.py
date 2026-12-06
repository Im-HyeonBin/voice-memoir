"""Test the whole segment-finding flow (candidates -> chunk check -> competitor comparison -> overlapping segments -> applying human confirmation) with a fake engine."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from vm.audio import SR
from vm.speakers import (Clip, SearchResult, Target, apply_review, join_phrases, match_record, search)

from conftest import FakeCache, compose, fake_embedding, record

ME_EMB = fake_embedding(np.full(SR, 0.5, np.float32))
OTHER_EMB = fake_embedding(np.full(SR, -0.5, np.float32))


def make_target(engine, rivals=True, enroll=True) -> Target:
    return Target(ME_EMB[None], ME_EMB[None], "시험",
                  rivals_wide=OTHER_EMB[None] if rivals else np.zeros((0, 3), np.float32),
                  rivals_narrow=OTHER_EMB[None] if rivals else np.zeros((0, 3), np.float32),
                  margin=engine.cal.rival_margin,
                  enroll=np.full(3 * SR, 0.5, np.float32) if enroll else None)


class StripOthers:
    """Fake target speaker extraction: removes the other person's samples. It counts the calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, mix, enroll, key=None):
        self.calls.append(key)
        return np.where(mix < 0, 0, mix).astype(np.float32)


@pytest.fixture
def scene(engine):
    # 0-6 s target, 6-12 s another person, 12-18 s the target overlaps weakly on top of another person, 18-24 s another person
    wav = compose(("me", 6), ("other", 6), ("mix", 6), ("other", 6))
    rec = record(engine, "a.wav", wav)
    return rec, FakeCache({"a.wav": wav})


def test_search_finds_target_and_not_others(engine, scene):
    rec, cache = scene
    res = search([rec], make_target(engine), engine, cache)
    assert len(res.clips) == 1
    c = res.clips[0]
    assert c.start <= 0.1 and 5.5 <= c.end <= 6.5
    assert not c.overlap and c.date == date(2020, 5, 1)
    assert all(m.end <= 6.5 or m.start >= 6.5 for m in res.maybe)
    assert not any(m.start < 18 and m.end > 12 for m in res.maybe)  # Overlapping segments cannot be found without the extractor


def test_rival_margin_blocks_mixed_region(engine):
    """Without competitors a mixed segment is included once it clears the reference threshold, but comparison with competitors removes it."""
    wav = compose(("mix", 8))
    rec = record(engine, "m.wav", wav)
    cache = FakeCache({"m.wav": wav})
    lenient = search([rec], make_target(engine, rivals=False), engine, cache, threshold=0.40)
    strict = search([rec], make_target(engine), engine, cache, threshold=0.40)
    assert sum(c.duration for c in lenient.clips) > 6
    assert strict.clips == []


def test_overlap_extraction_goes_to_review_list_only(engine, scene):
    rec, cache = scene
    ext = StripOthers()
    res = search([rec], make_target(engine), engine, cache, extractor=ext)
    assert len(res.clips) == 1  # Included segments stay as they are
    ov = [m for m in res.maybe if m.overlap]
    assert ov, "겹친 구간을 확인 목록에 올려야 한다"
    assert all(11 <= m.start and m.end <= 19 for m in ov)
    assert sum(m.duration for m in ov) >= 4
    assert ext.calls and all(k[0] == "a.wav" for k in ext.calls)  # Give a key so the same segment is not extracted again


def test_overlap_skipped_for_phone_recordings_and_without_enroll(engine):
    wav = compose(("mix", 8))
    ext = StripOthers()
    phone = record(engine, "p.wav", wav, narrowband=True)
    search([phone], make_target(engine), engine, FakeCache({"p.wav": wav}), extractor=ext)
    wide = record(engine, "w.wav", wav)
    search([wide], make_target(engine, enroll=False), engine, FakeCache({"w.wav": wav}), extractor=ext)
    assert ext.calls == []


def test_phone_recordings_use_narrow_prototypes(engine):
    t = make_target(engine)
    t.narrow = OTHER_EMB[None]
    wav = compose(("other", 6))
    phone = record(engine, "p.wav", wav, narrowband=True)
    assert np.allclose(t.protos(phone), OTHER_EMB[None])


def test_match_record_trims_neighbouring_other_speaker(engine):
    wav = compose(("other", 3), ("me", 6), ("other", 3))
    rec = record(engine, "b.wav", wav)
    clips = match_record(rec, ME_EMB[None], 0.6)
    assert len(clips) == 1
    assert 2.5 <= clips[0].start <= 3.5 and 8.5 <= clips[0].end <= 9.5


def test_join_phrases_only_across_silence(engine):
    rec = record(engine, "c.wav", compose(("me", 3), ("quiet", 1), ("me", 3)))
    # Make the 1 s pause have no speech window (in reality speech detection empties pauses)
    keep = ~((rec.windows[:, 0] < 4) & (rec.windows[:, 1] > 3))
    rec.windows, rec.embeddings = rec.windows[keep], rec.embeddings[keep]
    a = Clip("c.wav", None, "unknown", 0.0, 3.0, 0.9, 0.9)
    b = Clip("c.wav", None, "unknown", 4.0, 7.0, 0.8, 0.8)
    joined = join_phrases(rec, [a, b])
    assert len(joined) == 1 and (joined[0].start, joined[0].end) == (0.0, 7.0)
    assert joined[0].score == pytest.approx(0.85)

    # A 1 s backchannel: a 1.5 s piece straddling this gap mixes both voices, so by score it does not look like another person. It is still not bridged
    other = record(engine, "d.wav", compose(("me", 3), ("other", 1), ("me", 3)))
    assert len(join_phrases(other, [a, b])) == 2
    assert len(join_phrases(rec, [a, b], max_gap=0.5)) == 2  # Not bridged when the gap is too long


# -- Applying human confirmation --------------------------------

def clip(s, e, score=0.7, path="a.wav", **kw):
    return Clip(path, date(2020, 1, 1), "filename", s, e, score, score, **kw)


def test_apply_review_rejected_and_accepted(engine, scene):
    rec, _ = scene
    res = SearchResult([clip(0, 6), clip(10, 12)], [])
    out = apply_review(res, [rec], accepted=[("a.wav", 20.0, 23.0)], rejected=[("a.wav", 9.5, 12.0)])
    spans = [(c.start, c.end, c.confirmed) for c in out.clips]
    assert spans == [(0, 6, False), (20.0, 23.0, True)]  # Leave out the "No" answers and always include the "Yes" answers


def test_apply_review_small_rejection_does_not_drop_clip(engine, scene):
    rec, _ = scene
    out = apply_review(SearchResult([clip(0, 6)], []), [rec], [], [("a.wav", 5.0, 7.0)])
    assert len(out.clips) == 1  # Kept if only the last 1 s overlaps (dropped only when more than half overlaps)


def test_apply_review_keeps_overlap_items_next_to_kept_clip(engine, scene):
    """An overlapping segment sits right next to an included segment, so their boundaries overlap slightly. A slight overlap must not remove it from the confirmation list."""
    rec, _ = scene
    res = SearchResult([clip(0, 6)], [clip(5.5, 9.0, overlap=True), clip(1.0, 4.0, score=0.5)])
    out = apply_review(res, [rec], [], [])
    assert [(m.start, m.end) for m in out.maybe] == [(5.5, 9.0)]


def test_apply_review_removes_decided_items_and_sorts(engine, scene):
    rec, _ = scene
    res = SearchResult([], [clip(10, 12, score=0.5), clip(14, 16, score=0.6), clip(18, 20, score=0.4)])
    out = apply_review(res, [rec], accepted=[], rejected=[("a.wav", 11.5, 12.5)])
    assert [(m.start, m.score) for m in out.maybe] == [(14, 0.6), (18, 0.4)]  # Excluding the answered ones, in order of similarity


def test_discover_sample_cost_does_not_grow_with_recording_length(engine):
    """When choosing the segments to listen to for each voice, only the surroundings of the representative piece are examined, not the whole recording (the problem that took tens of minutes on recordings of several hours)."""
    from vm.audio import AudioCache  # noqa: F401  (to check the form)
    from vm.speakers import discover_speakers

    def embedded_rows(minutes):
        wav = compose(*[(("me", "other")[i % 2], 5.0) for i in range(minutes * 12)])
        rec = record(engine, "long.wav", wav)
        rows = []
        real = engine.embed
        engine.embed = lambda w, win: rows.append(len(win)) or real(w, win)
        try:
            clusters = discover_speakers([rec], engine, FakeCache({"long.wav": wav}))
        finally:
            engine.embed = real
        return clusters, sum(rows)

    short_clusters, short_rows = embedded_rows(2)
    long_clusters, long_rows = embedded_rows(20)
    assert len(long_clusters) >= 2
    for c in long_clusters:  # The segments to listen to are chosen around the representative piece
        p, s, e = c.sample
        assert any(abs(s - ms) <= 8 + 6 for _, ms, _ in c.members[:6])
    assert long_rows <= short_rows * 2  # Even if the recording is 10 times longer, the number of pieces to check stays almost the same


def test_merge_fragments_joins_same_person_only():
    """If one person was split into two clusters they are merged, and they are not merged with another person. Phone-quality clusters are merged separately."""
    from vm.speakers import _merge_fragments, _normalize

    rng = np.random.default_rng(0)

    def windows(center, n):
        return np.stack([_normalize(center + rng.normal(0, 0.05, 3)) for _ in range(n)])

    me_a, me_b = windows(np.array([1.0, 0.15, 0.1]), 10), windows(np.array([1.0, -0.15, 0.1]), 10)
    other = windows(np.array([0.0, 1.0, 0.1]), 10)
    me_phone = windows(np.array([1.0, 0.0, 0.1]), 10)
    emb = np.vstack([me_a, me_b, other, me_phone])
    labels = np.repeat([0, 1, 2, 3], 10)
    narrow = np.repeat([False, False, False, True], 10)
    cents = _merge_fragments(emb, labels, narrow, sure=0.8)
    assert len(cents) == 3  # me_a + me_b, other, me_phone (separate)
    sims = cents @ np.stack([_normalize(me_a.mean(0) + me_b.mean(0)), _normalize(other.mean(0))]).T
    assert (sims.max(0) > 0.99).all()


def test_reference_follows_sure_chain(engine):
    """A cluster that is clearly the same voice as a cluster clearly the same as the reference recording is treated as the same person, even if it is less similar to the reference directly
    (in real meeting recordings one person was split into dozens of clusters, and their own clusters became competitors and blocked their own voice). Other people stay competitors."""
    from dataclasses import replace as dc_replace

    import vm.speakers as sp
    from vm.speakers import SpeakerCluster, _normalize, target_from_reference
    engine.cal = dc_replace(engine.cal, chain=True)  # Following is turned on by the model threshold (only the default model has it on)

    def cluster(i, v):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, 10.0, ["x.wav"], [("x.wav", 0.0, 1.5)])

    a = cluster(1, [0.75, 0.66, 0.1])   # Clearly the same as the reference recording
    b = cluster(2, [0.3, 0.95, 0.1])    # Less similar to the reference but clearly the same as a
    c = cluster(3, [0.0, -1.0, 0.1])    # Another person
    cal = engine.cal
    assert float(b.centroid @ ME_EMB) < cal.same_person and float(b.centroid @ a.centroid) >= cal.same_person_sure
    ref = compose(("me", 4))
    t = target_from_reference(engine, ref, [a, b, c], augment=False)
    assert any(np.allclose(p, b.centroid) for p in t.wide)  # b is also included in the reference fingerprint
    assert len(t.rivals_wide) == 1 and np.allclose(t.rivals_wide[0], c.centroid)
    old = sp.SURE_CHAIN
    try:
        sp.SURE_CHAIN = False
        t0 = target_from_reference(engine, ref, [a, b, c], augment=False)
        assert len(t0.rivals_wide) == 2  # Without following, b becomes a competitor
    finally:
        sp.SURE_CHAIN = old


def test_auto_discovery_follows_same_person(engine):
    """In auto-discovery, choosing just one voice also uses the clusters clearly the same as it (and the clusters clearly the same as those).
    Other people stay competitors, and with follow=False only the chosen ones are used."""
    from dataclasses import replace as dc_replace

    from vm.speakers import SpeakerCluster, _normalize, follow_same_person, target_from_clusters

    def cluster(i, v):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, 10.0, ["x.wav"], [("x.wav", 0.0, 1.5)])

    a = cluster(1, [1.0, 0.0, 0.1])
    b = cluster(2, [0.75, 0.66, 0.1])   # Clearly the same as a
    c = cluster(3, [0.3, 0.95, 0.1])    # Less similar to a but clearly the same as b
    d = cluster(4, [0.0, -1.0, 0.1])    # Another person
    sure = engine.cal.same_person_sure
    assert follow_same_person({1}, [a, b, c, d], sure) == {2, 3}
    engine.cal = dc_replace(engine.cal, chain=True)
    t = target_from_clusters([a], [a, b, c, d], engine)
    assert t.info["followed"] == [2, 3]
    assert len(t.rivals_wide) == 1 and np.allclose(t.rivals_wide[0], d.centroid)
    t0 = target_from_clusters([a], [a, b, c, d], engine, follow=False)
    assert t0.info["followed"] == [] and len(t0.rivals_wide) == 3


def test_follow_starts_from_longest_pick_only(engine):
    """When several voices are chosen, following starts only from the longest-speaking voice (so it does not spread toward another person from a small mixed cluster)."""
    from dataclasses import replace as dc_replace

    from vm.speakers import SpeakerCluster, _normalize, target_from_clusters

    def cluster(i, v, sec):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, sec, ["x.wav"], [("x.wav", 0.0, 1.5)])

    main = cluster(1, [1.0, 0.0, 0.1], 60.0)
    frag = cluster(2, [0.8, -0.55, 0.1], 20.0)      # Clearly the same as main -> followed (different from mixed)
    mixed = cluster(3, [0.0, 0.8, 0.6], 5.0)        # A small cluster the person chose together (another person is mixed in)
    other = cluster(4, [0.0, 0.6, 0.8], 30.0)       # Another person who is clearly the same only as mixed
    engine.cal = dc_replace(engine.cal, chain=True)
    t = target_from_clusters([main, mixed], [main, frag, mixed, other], engine)
    assert t.info["followed"] == [2]
    assert any(np.allclose(r, other.centroid) for r in t.rivals_wide)  # Other people stay competitors


def test_reference_follows_from_most_similar_voice(engine):
    """If the voice most similar to the reference recording exceeds the 'same person' threshold (even if it does not exceed the 'sure' threshold), following starts from it."""
    from dataclasses import replace as dc_replace

    import vm.speakers as sp
    from vm.speakers import SpeakerCluster, _normalize, target_from_reference

    def cluster(i, v, sec):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, sec, ["x.wav"], [("x.wav", 0.0, 1.5)])

    top = cluster(1, [0.53, 0.85, 0.1], 40.0)    # Exceeds the same-person threshold (0.50) of the reference but not the sure threshold (0.56)
    frag = cluster(2, [0.0, 1.0, 0.3], 20.0)     # Clearly the same as top
    other = cluster(3, [0.0, -1.0, 0.1], 30.0)   # Another person
    engine.cal = dc_replace(engine.cal, chain=True)
    ref = compose(("me", 4))
    old = sp.REF_SEED_TOP
    try:
        sp.REF_SEED_TOP = False
        before = target_from_reference(engine, ref, [top, frag, other], augment=False)
        sp.REF_SEED_TOP = True
        after = target_from_reference(engine, ref, [top, frag, other], augment=False)
    finally:
        sp.REF_SEED_TOP = old
    assert len(before.rivals_wide) == 3
    assert len(after.rivals_wide) == 1 and np.allclose(after.rivals_wide[0], other.centroid)


def test_reference_does_not_follow_from_short_voice(engine):
    """Short clusters count as the same person, but the chase does not continue from them. In a real meeting, the chase went through a 6-second cluster with overlapping speech
    and jumped to another person's large cluster (373 s), collecting 18 minutes of that person's voice."""
    from dataclasses import replace as dc_replace

    import vm.speakers as sp
    from vm.speakers import SpeakerCluster, _normalize, target_from_reference

    def cluster(i, v, sec):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, sec, ["x.wav"], [("x.wav", 0.0, 1.5)])

    mine = cluster(1, [1.0, 0.0, 0.1], 60.0)
    mixed = cluster(2, [0.7, 0.7, 0.1], 6.0)      # A short mixed cluster that clearly resembles both the reference and another person
    other = cluster(3, [0.0, 1.0, 0.1], 300.0)    # Another person
    cal = engine.cal
    assert float(mixed.centroid @ other.centroid) >= cal.same_person_sure > float(other.centroid @ ME_EMB)
    engine.cal = dc_replace(cal, chain=True)
    ref = compose(("me", 4))
    old = sp.CHAIN_MIN_SEC
    try:
        t = target_from_reference(engine, ref, [mine, mixed, other], augment=False)
        sp.CHAIN_MIN_SEC = 0.0
        t0 = target_from_reference(engine, ref, [mine, mixed, other], augment=False)
    finally:
        sp.CHAIN_MIN_SEC = old
    assert sorted(t.info["sure"]) == [1, 2]
    assert len(t.rivals_wide) == 1 and np.allclose(t.rivals_wide[0], other.centroid)
    assert 3 in t0.info["sure"] and len(t0.rivals_wide) == 0  # Previously the chase followed the other person as well


def test_reference_seed_skips_short_top_voice(engine):
    """If the cluster closest to the reference recording is short, the chase starts from the closest cluster of sufficient length.
    In a real meeting the closest cluster was 5 seconds long, so the chase never started and that person's large cluster became a competitor, finding nothing."""
    from dataclasses import replace as dc_replace

    import vm.speakers as sp
    from vm.speakers import SpeakerCluster, _normalize, target_from_reference

    def cluster(i, v, sec):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, sec, ["x.wav"], [("x.wav", 0.0, 1.5)])

    tiny = cluster(1, [1.0, 0.0, 0.1], 5.0)       # A very similar short cluster, like a cut-out piece of the reference recording
    big = cluster(2, [0.53, 0.85, 0.1], 40.0)     # That person's large cluster: above the same-person threshold but below the sure threshold
    frag = cluster(3, [0.0, 1.0, 0.3], 20.0)      # Clearly the same as big
    other = cluster(4, [0.0, -1.0, 0.1], 30.0)    # Another person
    engine.cal = dc_replace(engine.cal, chain=True)
    ref = compose(("me", 4))
    old = sp.CHAIN_MIN_SEC
    try:
        t = target_from_reference(engine, ref, [tiny, big, frag, other], augment=False)
        sp.CHAIN_MIN_SEC = 0.0
        t0 = target_from_reference(engine, ref, [tiny, big, frag, other], augment=False)
    finally:
        sp.CHAIN_MIN_SEC = old
    assert sorted(t.info["sure"]) == [1, 2, 3] and t.info["sure"][2][0] == "top"
    assert len(t.rivals_wide) == 1 and np.allclose(t.rivals_wide[0], other.centroid)
    assert sorted(t0.info["sure"]) == [1] and len(t0.rivals_wide) == 3  # Previously their own cluster became a competitor


def test_reference_sure_threshold_knobs(engine):
    """Raising the threshold for direct similarity to the reference (REF_SURE_MIN) turns an ambiguously similar cluster of someone else into a voice to ask about
    rather than the same person, and it stays a competitor. With the default (None), behavior is the same as before."""
    from dataclasses import replace as dc_replace

    import vm.speakers as sp
    from vm.speakers import SpeakerCluster, _normalize, target_from_reference

    def cluster(i, v, sec):
        v = _normalize(np.array(v, np.float32))
        return SpeakerCluster(i, v, v, sec, ["x.wav"], [("x.wav", 0.0, 1.5)])

    engine.cal = dc_replace(engine.cal, chain=False)
    ref = compose(("me", 4))
    protos = target_from_reference(engine, ref, [], augment=False).wide
    me = _normalize(np.asarray(protos, np.float32).mean(0))
    cal = engine.cal
    # Make a cluster slightly more similar to the reference than same_person_sure
    rnd = np.random.default_rng(0).normal(size=me.shape).astype(np.float32)
    rnd = _normalize(rnd - (rnd @ me) * me)
    target_sim = cal.same_person_sure + 0.01
    near = cluster(2, target_sim * me + np.sqrt(1 - target_sim ** 2) * rnd, 30.0)
    mine = cluster(1, me, 60.0)
    old = sp.REF_SURE_MIN
    try:
        t = target_from_reference(engine, ref, [mine, near], augment=False)
        sp.REF_SURE_MIN = t.info["ref_sims"][2] + 0.01
        t2 = target_from_reference(engine, ref, [mine, near], augment=False)
    finally:
        sp.REF_SURE_MIN = old
    assert t.info["ref_sims"][2] >= cal.same_person_sure
    assert 2 in t.info["sure"] and 2 not in t.info["unsure"] and len(t.rivals_wide) == 0
    assert 2 not in t2.info["sure"] and 2 in t2.info["unsure"] and len(t2.rivals_wide) == 1
