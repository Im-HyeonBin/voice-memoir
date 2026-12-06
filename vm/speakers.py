"""Decides whose voice to find, and finds the segments in which that voice appears.

- Auto discovery: clusters the speaker fingerprints of the whole library and shows "the people who appear in this folder".
  You can choose even without a clean reference recording (for example, a parent who has passed away).
  Even for the same person, call recordings tend to be clustered separately, so the voices from regular recordings are
  converted to telephone quality and compared, and joined into one if they are the same person.
- Reference voice: specified with one short recording. Even if other people are mixed into the reference recording,
  the person who spoke the most is taken as the standard.

Finding segments has two stages. After taking candidates generously from 1.5-second pieces, the candidate segments are checked again in chunks of about
2 seconds. Short pieces have erratic scores and easily pick up a family member with a similar voice by mistake, but looking again in chunks
widens the gap greatly.

There are several reference fingerprints. Fingerprints of the target person's voice with reverberation, noise and compression applied are kept together,
and the closest one is compared. In return, a segment is included only when it is clearly more similar than the other people in the folder (competitors),
so that family members who sound alike are not mixed in as much as the standard is widened.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .audio import SR, AudioCache, is_narrowband, telephone_band
from .augment import narrow_variants, wide_variants
from .engine import EMB_DIM, HOP, WIN, VoiceEngine
from .library import FileRecord

# Similarity thresholds differ in numeric scale per model, so they are kept in engine.cal (Calibration in vm/engine.py).
PIECE_SEC = 2.0           # Length of the confirmation chunk. The boundaries of back-and-forth speech blur less than with 3 seconds
TOP_MEMBERS = 24          # Number of representative pieces per cluster
ENROLL_SEC = 10.0         # Length of the target person's voice given to target speaker extraction
OVERLAP_CONTEXT = 4.0     # Length (seconds) including the lead-in and tail fed into target speaker extraction
MERGE_LINKAGE = "average"   # Method for merging the split clusters of the same person
MERGE_OFFSET = 0.0          # Merge threshold = same_person_sure + this value
REF_SEED_TOP = True         # Reference recording: if the most similar voice exceeds the same-person threshold, the chase continues from there too
SURE_CHAIN = True           # Reference recording: what is 'clearly the same voice' and also what is clearly the same voice as that count as the same person
CHAIN_MIN_SEC = 8.0         # Reference recording: the chase does not start from a cluster shorter than this (it is still seen as the same person)
MIN_CLUSTER_SEC = 4.0       # Voices that spoke for less than this are not offered as voice cards
MINOR_RIVAL_SEC: float | None = None  # If set, short voices (this length or longer) that were not offered as cards are also kept as competitors
SURE_PROTO_MIN_COHESION = 0.0  # When adding the fingerprint of a cluster regarded as the same person to the reference, the windows within the cluster must be at least this tightly grouped (filters out mixed clusters)
REF_SURE_MIN: float | None = None    # Reference recording: the value to exceed to be regarded as the same person by direct similarity to the reference (same_person_sure if unset)
CHAIN_SURE_MIN: float | None = None  # Reference recording: the similarity between clusters to exceed to be regarded as the same person by the chase (same_person_sure if unset)
SAMPLE_CONTEXT = 8.0      # For each voice, segments to listen to are chosen within this much before and after the representative piece


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _cluster(emb: np.ndarray, distance: float, linkage: str = "average") -> np.ndarray:
    if len(emb) < 2:
        return np.zeros(len(emb), dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage=linkage,
        distance_threshold=distance,
    )
    return model.fit_predict(emb)


def _merge_fragments(emb: np.ndarray, labels: np.ndarray, narrow: np.ndarray, sure: float) -> np.ndarray:
    """If one person was split into several clusters, merges clusters whose representative fingerprints are as similar as 'clearly the same person' (sure) and returns the new representative fingerprints.

    When short pieces are clustered, in recordings where one person's voice varies slightly, such as a long meeting recorded from far away,
    one person was split into dozens of clusters (AMI meetings). A cluster's representative fingerprint is more stable than a piece, so clustering once more merges them. Telephone-quality clusters and regular clusters are
    merged separately (the two are linked below with telephone-quality fingerprints).
    """
    groups = [np.where(labels == k)[0] for k in range(labels.max() + 1)]
    cents = np.stack([_normalize(emb[g].mean(0)) for g in groups])
    phone = np.array([narrow[g].mean() >= 0.5 for g in groups])
    out = []
    for kind in (False, True):
        ks = np.where(phone == kind)[0]
        if len(ks) == 0:
            continue
        lab = _cluster(cents[ks], 1 - (sure + MERGE_OFFSET), MERGE_LINKAGE)
        for m in range(lab.max() + 1):
            idx = np.concatenate([groups[k] for k in ks[lab == m]])
            out.append(_normalize(emb[idx].mean(0)))
    return np.stack(out)


def _sim(emb: np.ndarray, protos: np.ndarray) -> np.ndarray:
    """For each piece, the similarity to the closest of the several reference fingerprints."""
    return (emb @ protos.T).max(axis=1)


def _empty() -> np.ndarray:
    return np.zeros((0, EMB_DIM), np.float32)


@dataclass
class Target:
    """Reference fingerprints of the target person. Kept separately for regular recordings and for telephone-quality recordings."""
    wide: np.ndarray
    narrow: np.ndarray
    source: str
    info: dict = field(default_factory=dict)
    rivals_wide: np.ndarray = field(default_factory=_empty)
    rivals_narrow: np.ndarray = field(default_factory=_empty)
    margin: float = 0.0  # Must be more similar than the competitor by at least this much to be included
    enroll: np.ndarray | None = None  # The target person's voice (the clean side) given to target speaker extraction

    def __post_init__(self):
        self.wide = np.atleast_2d(self.wide).astype(np.float32)
        self.narrow = np.atleast_2d(self.narrow).astype(np.float32)
        dim = self.wide.shape[1]  # The fingerprint length differs per model
        if self.rivals_wide.shape[1] != dim:
            self.rivals_wide = np.zeros((0, dim), np.float32)
        if self.rivals_narrow.shape[1] != dim:
            self.rivals_narrow = np.zeros((0, dim), np.float32)

    def protos(self, rec: FileRecord) -> np.ndarray:
        return self.narrow if rec.narrowband else self.wide

    def rivals(self, rec: FileRecord) -> np.ndarray:
        return self.rivals_narrow if rec.narrowband else self.rivals_wide

    def set_rivals(self, clusters: list["SpeakerCluster"], exclude: set[int] = frozenset()) -> "Target":
        """Treats the other people in the folder as competitors. exclude is the numbers of voices that are the same person as the target."""
        others = [c for c in clusters if c.index not in exclude] + list(getattr(clusters, "minor", []))
        empty = np.zeros((0, self.wide.shape[1]), np.float32)
        self.rivals_wide = np.stack([c.wide for c in others if c.wide is not None]) if any(
            c.wide is not None for c in others) else empty
        self.rivals_narrow = np.stack([c.narrow for c in others]) if others else empty
        return self


@dataclass
class SpeakerCluster:
    index: int
    wide: np.ndarray | None       # Reference fingerprints for regular recordings (nobody appears only in call recordings)
    narrow: np.ndarray            # Telephone-quality reference fingerprints
    seconds: float
    files: list[str]
    members: list[tuple[str, float, float]]  # Representative piece (file, start, end)
    phone_linked: bool = False
    sample: tuple[str, float, float] | None = None
    cohesion: float = 1.0         # Average similarity between the cluster's windows and the representative fingerprint (low if several people are mixed)

    @property
    def centroid(self) -> np.ndarray:
        return self.wide if self.wide is not None else self.narrow


def _narrow_proto(engine: VoiceEngine, cache: AudioCache,
                  members: list[tuple[str, float, float]]) -> np.ndarray:
    """Converts the pieces of regular recordings to telephone quality and extracts fingerprints again."""
    pieces, spans, t = [], [], 0.0
    for path, s, e in members:
        x = telephone_band(cache.slice(path, s, e))
        pieces.append(x)
        spans.append((t, t + len(x) / SR))
        t += len(x) / SR
    emb = engine.embed(np.concatenate(pieces), np.asarray(spans, np.float32))
    return _normalize(emb.mean(0))


def _variant_protos(engine: VoiceEngine, wav: np.ndarray, windows: np.ndarray,
                    variants: dict[str, np.ndarray]) -> list[np.ndarray]:
    return [_normalize(engine.embed(v, windows).mean(0)) for v in variants.values()]


def _augment(engine: VoiceEngine, pieces: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Applies recording conditions to the target person's regular-recording pieces to build more reference fingerprints."""
    spans, t = [], 0.0
    for x in pieces:
        spans.append((t, t + len(x) / SR))
        t += len(x) / SR
    wav = np.concatenate(pieces)
    windows = np.asarray(spans, np.float32)
    return (_variant_protos(engine, wav, windows, wide_variants(wav)),
            _variant_protos(engine, wav, windows, narrow_variants(wav)))


class ClusterList(list):
    """List of voice cards. minor holds the short voices not offered as cards (used only as competitors when MINOR_RIVAL_SEC is set)."""
    minor: list = []


def discover_speakers(records: list[FileRecord], engine: VoiceEngine, cache: AudioCache,
                      distance: float | None = None, min_seconds: float | None = None,
                      max_windows: int = 4000, seed: int = 0, merge: bool = True) -> list[SpeakerCluster]:
    """Returns the people who appear in the library, in descending order of speaking time. With merge, the split clusters of the same person are merged."""
    min_seconds = MIN_CLUSTER_SEC if min_seconds is None else min_seconds
    owners = [(ri, wi) for ri, r in enumerate(records) for wi in range(len(r.windows))]
    if not owners:
        return []
    emb = np.concatenate([r.embeddings for r in records if len(r.embeddings)])
    narrow_win = np.array([records[ri].narrowband for ri, _ in owners])

    # If there are too many windows, only some are clustered and the rest are attached to the nearest cluster.
    pick = np.arange(len(emb))
    if len(emb) > max_windows:
        pick = np.sort(np.random.default_rng(seed).choice(len(emb), max_windows, replace=False))
    labels = _cluster(emb[pick], engine.cal.cluster_distance if distance is None else distance)
    if merge and engine.cal.merge:
        centroids = _merge_fragments(emb[pick], labels, narrow_win[pick], engine.cal.same_person_sure)
    else:
        centroids = np.stack([_normalize(emb[pick][labels == k].mean(0)) for k in range(labels.max() + 1)])
    assign = (emb @ centroids.T).argmax(1)

    raw = []
    for k in range(len(centroids)):
        idx = np.where(assign == k)[0]
        if len(idx) == 0:
            continue
        top = idx[np.argsort(-(emb[idx] @ centroids[k]))][:TOP_MEMBERS]
        members = [(records[owners[m][0]].path, *map(float, records[owners[m][0]].windows[owners[m][1]]))
                   for m in top]
        raw.append({
            "centroid": centroids[k], "idx": idx, "members": members,
            "cohesion": float((emb[idx] @ centroids[k]).mean()),
            "narrow_share": float(narrow_win[idx].mean()),
            "files": {records[owners[m][0]].path for m in idx},
        })

    wide = [c for c in raw if c["narrow_share"] < 0.5]
    narrow_only = [c for c in raw if c["narrow_share"] >= 0.5]
    for c in wide:
        c["narrow"] = _narrow_proto(engine, cache, c["members"]) if narrow_only else c["centroid"]
        c["linked"] = False

    # If a call-recording cluster is the same person as someone in the regular recordings, they are joined into one.
    clusters_out = []
    for n in narrow_only:
        best = max(wide, key=lambda c: float(c["narrow"] @ n["centroid"]), default=None)
        if best is not None and float(best["narrow"] @ n["centroid"]) >= engine.cal.link:
            best["idx"] = np.concatenate([best["idx"], n["idx"]])
            best["files"] |= n["files"]
            best["narrow"] = _normalize(best["narrow"] + n["centroid"])
            best["linked"] = True
        else:
            clusters_out.append(SpeakerCluster(0, None, n["centroid"], 0.0, [], n["members"], cohesion=n["cohesion"]))
            clusters_out[-1].seconds = len(n["idx"]) * HOP + (WIN - HOP)
            clusters_out[-1].files = sorted(n["files"])
    for c in wide:
        clusters_out.append(SpeakerCluster(
            0, c["centroid"], c["narrow"], len(c["idx"]) * HOP + (WIN - HOP),
            sorted(c["files"]), c["members"], phone_linked=c["linked"], cohesion=c["cohesion"]))

    minor = sorted((c for c in clusters_out if c.seconds < min_seconds and MINOR_RIVAL_SEC is not None
                    and c.seconds >= MINOR_RIVAL_SEC), key=lambda c: c.seconds, reverse=True)
    clusters_out = ClusterList(c for c in clusters_out if c.seconds >= min_seconds)
    clusters_out.sort(key=lambda c: c.seconds, reverse=True)
    for i, c in enumerate(clusters_out, 1):
        c.index = i
        c.sample = _sample_clip(c, records, engine, cache)
    for i, c in enumerate(minor, 1):
        c.index = -i  # So that it does not overlap with the card numbers
    clusters_out.minor = minor
    return clusters_out


def _sample_clip(c: SpeakerCluster, records: list[FileRecord], engine: VoiceEngine,
                 cache: AudioCache, max_len: float = 6.0) -> tuple[str, float, float]:
    """Representative segment to listen to: picks the most certain segment within SAMPLE_CONTEXT seconds before and after the representative piece.

    Previously the whole file containing the representative piece was searched, and on recordings several hours long that meant one full search per voice,
    so splitting voices took tens of minutes (2 hours of AMI meetings). Looking only around the representative piece is fast regardless of the recording length.
    """
    target = Target(c.centroid, c.narrow, "cluster")
    by_path = {r.path: r for r in records}
    best = None
    for path, s, e in c.members[:6]:
        rec = by_path[path]
        near = (rec.windows[:, 1] > s - SAMPLE_CONTEXT) & (rec.windows[:, 0] < e + SAMPLE_CONTEXT)
        local = replace(rec, windows=rec.windows[near], embeddings=rec.embeddings[near])
        for clip in find_clips([local], target, engine, cache):
            if best is None or (clip.score, clip.duration) > (best.score, best.duration):
                best = clip
    if best is None:
        return c.members[0]
    take = min(best.duration, max_len)
    mid = (best.start + best.end) / 2
    return best.path, max(best.start, mid - take / 2), max(best.start, mid - take / 2) + take


def _join_enroll(pieces: list[np.ndarray], cut: bool = True) -> np.ndarray | None:
    """The target person's voice for target speaker extraction: joins pieces up to ENROLL_SEC. With cut, up to WIN seconds per piece."""
    out, total = [], 0
    for x in pieces:
        x = x[: int(WIN * SR)] if cut else x
        out.append(x)
        total += len(x)
        if total >= ENROLL_SEC * SR:
            break
    return np.concatenate(out).astype(np.float32) if total >= 2 * SR else None


def follow_same_person(seeds: set[int], clusters: list[SpeakerCluster], sure: float) -> set[int]:
    """Follows voices that are as similar to the seeds voices as 'clearly the same person' (sure), and returns the numbers of the newly found voices.

    Voices that are clearly the same as a followed voice are followed again. When one person has been split into several clusters,
    such as in a long recording made from far away, this spares the person from choosing each cluster one by one.
    """
    cents = {c.index: c.centroid for c in clusters}
    found, frontier = set(seeds) & set(cents), set(seeds) & set(cents)
    while frontier:
        ref = np.stack([cents[j] for j in frontier])
        frontier = {i for i, v in cents.items() if i not in found and float((ref @ v).max()) >= sure}
        found |= frontier
    return found - set(seeds)


def target_from_clusters(selected: list[SpeakerCluster], clusters: list[SpeakerCluster] | None = None,
                         engine: VoiceEngine | None = None, cache: AudioCache | None = None,
                         augment: bool = True, follow: bool | None = None) -> Target:
    """Builds the reference fingerprints from the voice clusters chosen as 'the same person' (one or more).

    If clusters is given, the voices not chosen are treated as competitors. With follow (the default is the model threshold chain), from the chosen voices
    it follows the voices clearly the same as the one that spoke the longest, adds them to the reference fingerprints and removes them from the competitors (info["followed"]).
    Following from all the chosen voices went from a small cluster with a little of another person's voice mixed in toward that other person,
    and in a real meeting recording the share of other people in what was included rose to 11% (following only from the single longest voice gives 1.4%).
    """
    follow = (engine is not None and engine.cal.chain) if follow is None else follow
    extra = set()
    if follow and clusters and engine is not None and selected:
        main = max(selected, key=lambda c: c.seconds)
        extra = follow_same_person({main.index}, clusters, engine.cal.same_person_sure) - {c.index for c in selected}
    wides = [c.wide for c in selected if c.wide is not None]
    narrow = [_normalize(np.mean([c.narrow for c in selected], axis=0))]
    wide = [_normalize(np.mean(wides, axis=0))] if wides else list(narrow)
    if augment and wides and engine is not None and cache is not None:
        members = [m for c in selected if c.wide is not None for m in c.members][:TOP_MEMBERS]
        more_wide, more_narrow = _augment(engine, [cache.slice(p, s0, e0) for p, s0, e0 in members])
        wide += more_wide
        narrow += more_narrow
    enroll = None
    if cache is not None:
        pieces = [cache.slice(p, s0, e0) for c in selected if c.wide is not None for p, s0, e0 in c.members]
        enroll = _join_enroll(pieces)
    followed = [c for c in clusters or [] if c.index in extra and c.cohesion >= SURE_PROTO_MIN_COHESION]
    wide += [c.wide for c in followed if c.wide is not None]
    narrow += [c.narrow for c in followed]
    target = Target(np.stack(wide), np.stack(narrow), "자동 발견",
                    {"clusters": [c.index for c in selected], "seconds": sum(c.seconds for c in selected),
                     "followed": sorted(extra)},
                    margin=engine.cal.rival_margin if engine is not None else 0.0, enroll=enroll)
    if clusters:
        target.set_rivals(clusters, exclude={c.index for c in selected} | extra)
    return target


def target_from_reference(engine: VoiceEngine, wav: np.ndarray,
                          clusters: list[SpeakerCluster] | None = None, augment: bool = True,
                          same: set[int] = frozenset(), sure_protos: bool = True) -> Target:
    """Takes the fingerprint of the person who spoke the most in the reference recording as the standard.

    If clusters is given, the voices that look like a different person from the reference recording are treated as competitors.
    Only voices clearly the same as the reference recording are regarded as the same person, and ambiguous voices are treated as other people (competitors).
    The numbers of ambiguous voices are kept in info["unsure"] so that a person is asked. same is the numbers of voices that a person
    confirmed as the same person; they are removed from the competitors and added to the reference fingerprints. With sure_protos, voices that are clearly the same
    are also added to the reference fingerprints (the person's voice recorded in noisy places or from far away is taken as a standard to find more).
    """
    windows, emb = engine.analyze_wave(wav)
    if len(emb) == 0:
        raise ValueError("참고 녹음에서 말소리를 찾지 못했어요. 1초 넘게 말하는 부분이 있는지 확인해 주세요.")
    cal = engine.cal
    labels = _cluster(emb, cal.cluster_distance) if len(emb) >= 4 else np.zeros(len(emb), int)
    used = labels == np.bincount(labels).argmax()
    phone_ref = is_narrowband(wav)
    wide = [_normalize(emb[used].mean(0))]
    narrow = list(wide) if phone_ref else [_normalize(engine.embed(telephone_band(wav), windows[used]).mean(0))]
    if augment and not phone_ref:
        wide += _variant_protos(engine, wav, windows[used], wide_variants(wav))
        narrow += _variant_protos(engine, wav, windows[used], narrow_variants(wav))
    info = {"windows": int(len(emb)), "used": int(used.sum()),
            "mixed": bool(len(set(labels.tolist())) > 1), "reference_is_phone": phone_ref, "unsure": []}
    if clusters:
        protos = np.vstack([np.stack(wide), np.stack(narrow)])
        sims = {c.index: float(_sim(c.centroid[None], protos)[0]) for c in clusters}
        # In a Korean video, another person's cluster resembled the reference recording by 0.77 to 0.78, entered as the same person, and included 12 to 20 seconds each of someone else's speech
        # (clusters of the same person are 0.81 or above). It is kept so it can be set separately from the chase threshold.
        ref_thr = max(cal.same_person_sure, REF_SURE_MIN or 0.0)
        chain_thr = max(cal.same_person_sure, CHAIN_SURE_MIN or 0.0)
        sure = {i for i, v in sims.items() if v >= ref_thr}
        ref_sims = dict(sims)  # Similarity measured directly to the reference recording (before it rises during the chase)
        via: dict[int, tuple[str | int, float]] = {i: ("ref", sims[i]) for i in sure}  # Why it was regarded as the same person
        if SURE_CHAIN and cal.chain:  # Voices that are clearly the same voice, and voices similar enough to be clearly the same, are regarded as the same person (following the split clusters)
            cents = {c.index: c.centroid for c in clusters}
            # For a short cluster the representative fingerprint wavers and overlapping speech is easily mixed in, so following from there crosses over to someone else's cluster.
            # When the speech segments changed slightly (silero-vad 6.3), in a real meeting the chase went through a 6-second mixed cluster and included 18 minutes of another person's voice,
            # or the closest cluster was 5 seconds long so the chase never started and not one bit of the person was found.
            big = {c.index for c in clusters if c.seconds >= CHAIN_MIN_SEC}
            frontier = sure & big
            if REF_SEED_TOP:
                # If the voice closest to the reference recording exceeds the 'same person' threshold (same_person), the chase continues from that voice too.
                # A short reference recording was not similar enough to a recording on another day to be 'clearly the same', so the chase did not start.
                # Real meeting 41% → 62% (other people 1.2% → 1.4%); the synthetic set, the similar uncle and the Korean videos were unchanged.
                pool = {i: v for i, v in sims.items() if i in big} or sims
                top = max(pool, key=pool.get)
                if sims[top] >= cal.same_person:
                    frontier.add(top)
                    sure.add(top)
                    via.setdefault(top, ("top", sims[top]))
            while frontier:
                idx = sorted(frontier)
                ref = np.stack([cents[j] for j in idx])
                frontier = set()
                for i, v in cents.items():
                    if i not in sure:
                        row = ref @ v
                        best = float(row.max())
                        sims[i] = max(sims[i], best)
                        if best >= chain_thr:
                            frontier.add(i)
                            via[i] = (idx[int(row.argmax())], best)
                sure |= frontier
                frontier &= big
        info["sure"] = {i: via[i] for i in sorted(sure)}
        info["ref_sims"] = ref_sims
        info["unsure"] = sorted((i for i, v in sims.items()
                                 if cal.same_person <= v < cal.same_person_sure or (i not in sure and v >= cal.same_person)),
                                key=lambda i: -sims[i])
        confirmed = [c for c in clusters if c.index in same
                     or (sure_protos and c.index in sure and c.cohesion >= SURE_PROTO_MIN_COHESION)]
        wide += [c.wide for c in confirmed if c.wide is not None]
        narrow += [c.narrow for c in confirmed]
    merged: list[list[float]] = []  # Join overlapping windows so the same sound does not go in twice
    for s0, e0 in windows[used]:
        if merged and s0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], float(e0))
        else:
            merged.append([float(s0), float(e0)])
    enroll = None if phone_ref else _join_enroll([wav[int(s0 * SR):int(e0 * SR)] for s0, e0 in merged], cut=False)
    target = Target(np.stack(wide), np.stack(narrow), "참고 녹음", info, margin=cal.rival_margin, enroll=enroll)
    if clusters:
        target.set_rivals(clusters, exclude=sure | set(same))
    return target


@dataclass
class Clip:
    path: str
    date: date | None
    date_source: str
    start: float
    end: float
    score: float   # Average of the similarity per chunk
    peak: float
    confirmed: bool = False  # Segments a person confirmed with 'Yes'
    overlap: bool = False    # Segments found through target speaker extraction that overlap other voices (for a person to confirm)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def year(self) -> int | None:
        return self.date.year if self.date else None


def match_record(rec: FileRecord, protos: np.ndarray, threshold: float,
                 gap: float = 0.4, min_len: float = 1.0) -> list[Clip]:
    """Stage 1: take candidate segments from piece scores."""
    if len(rec.windows) == 0:
        return []
    scores = _sim(rec.embeddings, np.atleast_2d(protos))
    hit = scores >= threshold
    win = rec.windows
    clips: list[Clip] = []
    i, n = 0, len(win)
    while i < n:
        if not hit[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and hit[j + 1] and win[j + 1][0] <= win[j][1] + gap:
            j += 1
        start, end = float(win[i][0]), float(win[j][1])
        # If a piece of another person overlaps before or after, only half of the overlapping part is taken.
        if i > 0 and not hit[i - 1] and win[i - 1][1] > start:
            start = (start + float(win[i - 1][1])) / 2
        if j + 1 < n and not hit[j + 1] and win[j + 1][0] < end:
            end = (end + float(win[j + 1][0])) / 2
        if end - start >= min_len:
            seg = scores[i:j + 1]
            clips.append(Clip(rec.path, rec.date, rec.date_source, start, end,
                              float(seg.mean()), float(seg.max())))
        i = j + 1
    return clips


def _runs(clip: Clip, edges: np.ndarray, sims: np.ndarray, mask: np.ndarray) -> list[Clip]:
    """Joins consecutive chunks that meet the condition into one segment."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        seg = sims[i:j + 1]
        out.append(Clip(clip.path, clip.date, clip.date_source, float(edges[i]), float(edges[j + 1]),
                        float(seg.mean()), float(seg.max())))
        i = j + 1
    return [c for c in out if c.duration >= 1.0]


def verify_clip(engine: VoiceEngine, wav: np.ndarray, clip: Clip, protos: np.ndarray,
                threshold: float, rivals: np.ndarray | None = None,
                margin: float = 0.0) -> tuple[list[Clip], list[Clip]]:
    """Stage 2: split the candidate segments into chunks of about 2 seconds and check again.

    If there are competitors, only chunks that are more similar by at least margin than the most similar competitor are kept.
    Returns: (confirmed segments, segments to check). The segments to check are chunks that fall slightly short of the standard
    but are more similar to the target person than to anyone else.
    """
    n = max(1, int(round(clip.duration / PIECE_SEC)))
    edges = np.linspace(clip.start, clip.end, n + 1)
    pieces = np.stack([edges[:-1], edges[1:]], axis=1).astype(np.float32)
    emb = engine.embed(wav, pieces)
    sims = _sim(emb, np.atleast_2d(protos))
    lead = sims - _sim(emb, rivals) if rivals is not None and len(rivals) else np.full(n, np.inf)
    ok = (sims >= threshold) & (lead >= margin)
    maybe = ~ok & (sims >= threshold - engine.cal.maybe_band) & (lead >= 0)
    return _runs(clip, edges, sims, ok), _runs(clip, edges, sims, maybe)


def join_phrases(rec: FileRecord, clips: list[Clip], max_gap: float = 1.2) -> list[Clip]:
    """Rejoins segments split by a short breathing pause into one sentence.

    If there is even one speech piece in between, it is not joined. A breathing pause has no speech, and speech in a gap of about 1 second
    could be a short backchannel from another person; in a 1.5-second piece both voices are mixed and it is hard to tell them apart by score.
    On the hard set every gap that was joined was a pause without speech (the result is the same as with the old rule).
    """
    if not clips:
        return clips
    centers = rec.windows.mean(1) if len(rec.windows) else np.zeros(0)
    out = [clips[0]]
    for c in clips[1:]:
        prev = out[-1]
        gap = c.start - prev.end
        inside = (centers > prev.end) & (centers < c.start)
        if 0 <= gap <= max_gap and not inside.any():
            w = prev.duration + c.duration
            out[-1] = Clip(prev.path, prev.date, prev.date_source, prev.start, c.end,
                           (prev.score * prev.duration + c.score * c.duration) / w,
                           max(prev.peak, c.peak))
        else:
            out.append(c)
    return out


@dataclass
class SearchResult:
    clips: list[Clip]   # Included segments
    maybe: list[Clip]   # Segments for a person to check


def find_overlaps(rec: FileRecord, wav: np.ndarray, target: Target, engine: VoiceEngine, extractor,
                  covered: list[Clip], threshold: float, floor: float | None = None) -> list[Clip]:
    """Of the speech the usual search missed, finds the target person's voice that was buried by overlapping with other voices, using target speaker extraction.

    Collects only windows that are at least slightly similar to the target person (floor or higher, default candidate_floor), widens them before and after up to OVERLAP_CONTEXT, extracts,
    and checks the extracted sound again in 2-second chunks. Only segments that pass both the standard and the competitor comparison are returned, for a person to confirm.
    Telephone-quality recordings are skipped because they are a condition the extraction model was not trained on.
    """
    if extractor is None or target.enroll is None or rec.narrowband or len(rec.windows) == 0:
        return []
    protos = target.protos(rec)
    sims = _sim(rec.embeddings, protos)
    floor = engine.cal.candidate_floor if floor is None else floor
    spans = []
    for (s, e), v in zip(rec.windows, sims):
        if v < floor or any(_overlap(s, e, c.start, c.end) > 0.5 * (e - s) for c in covered):
            continue
        if spans and s <= spans[-1][1] + 0.4:
            spans[-1][1] = max(spans[-1][1], float(e))
        else:
            spans.append([float(s), float(e)])
    out, dur = [], len(wav) / SR
    rivals = target.rivals(rec)
    for s, e in spans:
        if e - s < 1.0:
            continue
        half = max(OVERLAP_CONTEXT, e - s) / 2
        a = max(0.0, min((s + e) / 2 - half, dur - 2 * half))
        b = min(dur, a + 2 * half)
        y = extractor(wav[int(a * SR):int(b * SR)], target.enroll, key=(rec.path, round(a, 2), round(b, 2)))
        n = max(1, int(round((e - s) / PIECE_SEC)))
        edges = np.linspace(s, e, n + 1)
        emb = engine.embed(y, np.stack([edges[:-1] - a, edges[1:] - a], axis=1).astype(np.float32))
        sim = _sim(emb, protos)
        lead = sim - _sim(emb, rivals) if len(rivals) else np.full(n, np.inf)
        base = Clip(rec.path, rec.date, rec.date_source, s, e, 0.0, 0.0)
        out += [replace(c, overlap=True) for c in _runs(base, edges, sim, (sim >= threshold) & (lead >= target.margin))]
    return out


def search(records: list[FileRecord], target: Target, engine: VoiceEngine, cache: AudioCache,
           threshold: float | None = None, extractor=None, overlap_floor: float | None = None) -> SearchResult:
    """Finds, across the whole library, the segments of the target person's voice and the segments to check.

    If extractor (target speaker extraction, vm/tse.py) is given, it also finds segments overlapping other voices and adds them to the segments to check.
    """
    cal = engine.cal
    threshold = cal.threshold if threshold is None else threshold
    # Even the strict level takes candidates as generously as the default level. If the candidate threshold is raised together, the candidate segments change, the 2-second chunk
    # boundaries shift, and as a result the strict setting sometimes included more of the similar family member (hard set, uncle 0.9 → 2.5 s).
    # If only the threshold is raised on the same chunks, the included segments become a subset of the default level.
    candidate = max(cal.candidate_floor, min(threshold, cal.threshold) - cal.candidate_margin)
    clips: list[Clip] = []
    maybe: list[Clip] = []
    for rec in records:
        protos = target.protos(rec)
        cands = match_record(rec, protos, candidate)
        if not cands and extractor is None:
            continue
        wav = cache.get(rec.path)
        kept, unsure = [], []
        for c in cands:
            k, u = verify_clip(engine, wav, c, protos, threshold, target.rivals(rec), target.margin)
            kept += k
            unsure += u
        kept = join_phrases(rec, sorted(kept, key=lambda k: k.start))
        clips += kept
        maybe += unsure
        maybe += find_overlaps(rec, wav, target, engine, extractor, kept + unsure, threshold, overlap_floor)
    return SearchResult(clips, maybe)


def find_clips(records: list[FileRecord], target: Target, engine: VoiceEngine, cache: AudioCache,
               threshold: float | None = None) -> list[Clip]:
    return search(records, target, engine, cache, threshold).clips


# -- Applying what a person confirmed ----------------------

Region = tuple[str, float, float]  # (file, start, end)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def region_embedding(engine: VoiceEngine, cache: AudioCache, region: Region) -> np.ndarray:
    path, s0, e0 = region
    n = max(1, int(round((e0 - s0) / PIECE_SEC)))
    edges = np.linspace(s0, e0, n + 1)
    emb = engine.embed(cache.get(path), np.stack([edges[:-1], edges[1:]], axis=1).astype(np.float32))
    return _normalize(emb.mean(0))


def with_review(target: Target, engine: VoiceEngine, cache: AudioCache, records: list[FileRecord],
                accepted: list[Region], rejected: list[Region]) -> Target:
    """'Yes' segments are added to the reference fingerprints and 'No' segments to the competitors, and reflected in the next search."""
    narrow = {r.path: r.narrowband for r in records}
    t = replace(target, wide=target.wide.copy(), narrow=target.narrow.copy(),
                rivals_wide=target.rivals_wide.copy(), rivals_narrow=target.rivals_narrow.copy())
    for region in accepted:
        e = region_embedding(engine, cache, region)[None]
        if narrow.get(region[0]):
            t.narrow = np.vstack([t.narrow, e])
        else:
            t.wide = np.vstack([t.wide, e])
    for region in rejected:
        e = region_embedding(engine, cache, region)[None]
        if narrow.get(region[0]):
            t.rivals_narrow = np.vstack([t.rivals_narrow, e])
        else:
            t.rivals_wide = np.vstack([t.rivals_wide, e])
    return t


def apply_review(result: SearchResult, records: list[FileRecord],
                 accepted: list[Region], rejected: list[Region]) -> SearchResult:
    """Applies the person's judgment to the result as it is. 'No' is removed and 'Yes' is always included."""
    rec = {r.path: r for r in records}

    def rejected_part(c: Clip) -> bool:
        return any(p == c.path and _overlap(c.start, c.end, s0, e0) > 0.5 * c.duration for p, s0, e0 in rejected)

    clips = [c for c in result.clips if not rejected_part(c)]
    for p, s0, e0 in accepted:
        if p in rec and not any(c.path == p and _overlap(c.start, c.end, s0, e0) > 0.5 * (e0 - s0) for c in clips):
            r = rec[p]
            clips.append(Clip(p, r.date, r.date_source, s0, e0, 1.0, 1.0, confirmed=True))
    decided = accepted + rejected
    maybe = [m for m in result.maybe if not rejected_part(m)
             and not any(m.path == p and _overlap(m.start, m.end, s0, e0) > 0 for p, s0, e0 in decided)
             # Remove only those almost entirely inside an already included segment. Overlapping speech sits right next to included segments,
             # so their boundaries easily overlap a little, and removing anything that overlaps even slightly would make them all vanish from the list.
             and not any(m.path == c.path and _overlap(m.start, m.end, c.start, c.end) > 0.5 * m.duration
                         for c in clips)]
    clips.sort(key=lambda c: (c.path, c.start))
    maybe.sort(key=lambda c: -c.score)
    return SearchResult(clips, maybe)
