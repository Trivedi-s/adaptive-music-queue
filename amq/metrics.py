"""Session metrics beyond return (README "Evaluation", hypothesis H1).

All metrics are computed from what the environment logs during a session:

    history   env.history, [(track, Feedback), ...] in play order
    infos     [StepResult.info, ...] in the same order (ground truth: hidden style z,
              whether the style just shifted, whether the track was on the dislike list)

Metrics:

    skip_rate          share of tracks skipped (early or late)
    early_skip_rate    share of tracks skipped early
    in_style_share     share of tracks from the listener's true current style z_t
    recovery_time      after a hidden style switch at track t, the number of tracks up to and
                       including the first positive response (complete or better) to a track
                       from the new style. 1 = the agent got it right immediately.
                       A switch is "unrecovered" if the session ends, or the style switches
                       again, first; those switches are left out of the mean and counted
                       in `recovered_share` instead.
    recovered_share    share of hidden switches that were recovered
    false_switch_rate  of the times the agent played a track from the true style that was on
                       the listener's dislike list (a track-specific skip, not a mood change),
                       the share where the next track came from a different style although
                       the hidden style did not change
    distinct_artists   artists played in the session (mean per session when pooled)
    distinct_clusters  style clusters played in the session (mean per session when pooled)
    artist_repeat_rate share of tracks whose artist was played in the reward's artist window

Rates are pooled over events, not averaged per session: `pooled_metrics` sums the counts of
every session first, so a session with three switches weighs three times as much as one
with a single switch. A metric with no events (e.g. no switches) is NaN.
"""
import numpy as np

from .simulator import Feedback


def session_counts(history, infos, catalog):
    """Raw event counts for one session; `finalize` turns them into metrics."""
    if len(history) != len(infos):
        raise ValueError("history and infos must have the same length")
    tracks = np.array([track for track, _ in history], dtype=int)
    feedback = [fb for _, fb in history]
    z = np.array([info["z"] for info in infos], dtype=int)
    in_style = catalog.cluster[tracks] == z if len(tracks) else np.zeros(0, dtype=bool)
    n = len(tracks)

    shifts = [t for t in range(n) if infos[t]["shifted"]]
    recovery = []                                   # tracks to recover, one per recovered shift
    for i, t in enumerate(shifts):
        end = shifts[i + 1] if i + 1 < len(shifts) else n
        hit = next((u for u in range(t, end) if in_style[u] and feedback[u].is_positive), None)
        if hit is not None:
            recovery.append(hit - t + 1)

    opportunities = false_switches = 0
    for t in range(n - 1):
        if infos[t]["disliked"] and in_style[t] and not infos[t + 1]["shifted"]:
            opportunities += 1
            false_switches += not in_style[t + 1]

    return {
        "sessions": 1,
        "tracks": n,
        "skips": sum(fb.is_skip for fb in feedback),
        "early_skips": sum(fb == Feedback.EARLY_SKIP for fb in feedback),
        "in_style": int(in_style.sum()),
        "shifts": len(shifts),
        "recovery": recovery,
        "dislike_opportunities": opportunities,
        "false_switches": false_switches,
        "distinct_artists": len(set(catalog.artist[tracks].tolist())),
        "distinct_clusters": len(set(catalog.cluster[tracks].tolist())),
        "artist_repeats": sum(bool(info["artist_repeat"]) for info in infos),
    }


def _ratio(num, den):
    return num / den if den else float("nan")


def finalize(counts):
    """Metrics from (summed) session counts."""
    recovery = counts["recovery"]
    return {
        "skip_rate": _ratio(counts["skips"], counts["tracks"]),
        "early_skip_rate": _ratio(counts["early_skips"], counts["tracks"]),
        "in_style_share": _ratio(counts["in_style"], counts["tracks"]),
        "recovery_time": float(np.mean(recovery)) if recovery else float("nan"),
        "recovered_share": _ratio(len(recovery), counts["shifts"]),
        "false_switch_rate": _ratio(counts["false_switches"], counts["dislike_opportunities"]),
        "distinct_artists": _ratio(counts["distinct_artists"], counts["sessions"]),
        "distinct_clusters": _ratio(counts["distinct_clusters"], counts["sessions"]),
        "artist_repeat_rate": _ratio(counts["artist_repeats"], counts["tracks"]),
        "n_shifts": counts["shifts"],
        "n_dislike_opportunities": counts["dislike_opportunities"],
    }


def session_metrics(history, infos, catalog):
    """Metrics for one session (see the module docstring)."""
    return finalize(session_counts(history, infos, catalog))


def pooled_metrics(sessions, catalog):
    """Metrics pooled over many sessions, given as [(history, infos), ...]."""
    total = None
    for history, infos in sessions:
        counts = session_counts(history, infos, catalog)
        if total is None:
            total = counts
        else:
            for key, value in counts.items():
                total[key] = total[key] + value     # lists concatenate, numbers add
    if total is None:
        raise ValueError("no sessions given")
    return finalize(total)


METRIC_NAMES = ("skip_rate", "early_skip_rate", "in_style_share", "recovery_time",
                "recovered_share", "false_switch_rate", "distinct_artists",
                "distinct_clusters", "artist_repeat_rate")
