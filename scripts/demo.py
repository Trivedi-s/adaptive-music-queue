"""Terminal demo of the adaptive music queue.

Three modes:

  watch        One simulated session, track by track: the macro-action the agent chose,
               the track it played, the listener's feedback, and the agent's belief over
               the 8 styles after the update. The listener's hidden style is shown so the
               audience can see the agent catch up after a hidden switch (--hide-truth
               hides it).
  compare      The same simulated listener (same hidden style path, same dislikes) played
               by every agent: random, STAY, skip-streak, bandit, belief greedy, the trained
               SARSA agent and the oracle. With --listeners N, mean results over N listeners.
  interactive  You are the listener. Pick a style in your head, then answer each track with
               e / s / c / r / l (early skip, late skip, complete, replay, like) and watch
               the belief move toward your style. Change your mind mid-session to test
               recovery.

The trained SARSA agent is loaded from results/sarsa_q.npz, so the demo starts instantly.
If the file is missing (or with --retrain) it is trained once with the settings of
scripts/train_agents.py (20,000 sessions, about 45 s) and saved.

Usage:
  python scripts/demo.py                                    # watch an Abrupt listener
  python scripts/demo.py watch --profile picky --seed 1000000
  python scripts/demo.py compare --profile abrupt
  python scripts/demo.py compare --profile drifter --listeners 200
  python scripts/demo.py interactive
"""
import argparse
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from amq import PROFILES, Catalog, Feedback, ListenerEnv, RewardConfig, StepResult  # noqa: E402
from amq.agents import TDAgent  # noqa: E402
from amq.evaluate import EVAL_SEED_BASE, REFERENCE_AGENTS, make_envs, train  # noqa: E402
from amq.selector import Macro  # noqa: E402

Q_PATH = ROOT / "results" / "sarsa_q.npz"
# A held-out Abrupt listener whose SARSA return (+8.0) equals the median over the first 100
# held-out Abrupt listeners, so the default session is typical rather than a best case.
DEMO_SEED = 1_000_023
SESSION_LENGTH = 25
TRAINED = "SARSA (trained)"
BARS = "·▁▂▃▄▅▆▇█"
FEEDBACK_LABEL = {
    Feedback.EARLY_SKIP: "early skip",
    Feedback.LATE_SKIP: "late skip",
    Feedback.COMPLETE: "complete",
    Feedback.REPLAY: "replay",
    Feedback.LIKE: "like",
}
FEEDBACK_KEYS = {"e": Feedback.EARLY_SKIP, "s": Feedback.LATE_SKIP, "c": Feedback.COMPLETE,
                 "r": Feedback.REPLAY, "l": Feedback.LIKE}
COMPARE_ORDER = ["random", "content similarity (STAY)", "skip-streak k=2", "sliding-window bandit",
                 "selector-based bandit", "belief greedy (no learning)", TRAINED, "oracle"]


# ---- terminal formatting ---------------------------------------------------------

class Style:
    """ANSI colours, switched off for pipes and --no-color."""
    enabled = sys.stdout.isatty()

    @classmethod
    def _wrap(cls, code, text):
        return f"\033[{code}m{text}\033[0m" if cls.enabled else text

    @classmethod
    def good(cls, text):
        return cls._wrap("32", text)

    @classmethod
    def bad(cls, text):
        return cls._wrap("31", text)

    @classmethod
    def dim(cls, text):
        return cls._wrap("2", text)

    @classmethod
    def bold(cls, text):
        return cls._wrap("1", text)


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def fit(text, width):
    """Cut or pad `text` to exactly `width` terminal columns (wide characters count as 2)."""
    out, used = "", 0
    for c in text:
        w = display_width(c)
        if used + w > width - (1 if display_width(text) > width else 0):
            out += "…"
            used += 1
            break
        out += c
        used += w
    return out + " " * (width - used)


def belief_bar(belief):
    """One character per style cluster, height proportional to the belief."""
    return "".join(BARS[min(int(round(p * (len(BARS) - 1))), len(BARS) - 1)] for p in belief)


def feedback_text(feedback, width=10):
    text = f"{FEEDBACK_LABEL[feedback]:<{width}}"
    return Style.good(text) if feedback.is_positive else Style.bad(text)


def cluster_labels(data_dir=ROOT / "data"):
    """Short label per cluster from data/clusters.csv, e.g. 'latin, edm'."""
    clusters = pd.read_csv(data_dir / "clusters.csv").sort_values("cluster")
    return {int(r.cluster): ", ".join(g.strip() for g in r.top_genres.split(",")[:2])
            for r in clusters.itertuples()}


def track_text(catalog, track):
    return f"{catalog.names[track]} – {catalog.artist_names[catalog.artist[track]]}"


# ---- the trained agent ---------------------------------------------------------------

def load_agent(catalog, path=Q_PATH, episodes=20_000, seed=0, retrain=False, log=print):
    """The trained SARSA agent, from `path` if it exists, otherwise trained and saved there."""
    agent = TDAgent(catalog, method="sarsa", alpha=0.02, gamma=0.9, seed=seed,
                    session_length=SESSION_LENGTH)
    path = Path(path)
    if path.exists() and not retrain:
        saved = np.load(path)
        if saved["Q"].shape != agent.Q.shape:
            raise ValueError(f"{path} holds a Q-table of shape {saved['Q'].shape}, but the agent "
                             f"expects {agent.Q.shape}; rerun with --retrain")
        agent.Q, agent.visits = saved["Q"], saved["visits"]
    else:
        log(f"Training SARSA for {episodes:,} sessions (seed {seed}); this happens once...")
        start = time.time()
        train(agent, make_envs(catalog, PROFILES, SESSION_LENGTH), episodes,
              eval_every=episodes, eval_seeds=1, seed=seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, Q=agent.Q, visits=agent.visits, episodes=episodes, seed=seed,
                 alpha=agent.alpha, gamma=agent.gamma)
        log(f"Trained in {time.time() - start:.0f} s, saved to {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    agent.epsilon = 0.0
    return agent


def agent_belief(agent):
    """The belief an agent acts on, or None for agents without one."""
    if isinstance(agent, TDAgent):
        return agent.belief if agent.use_belief else None
    filt = getattr(agent, "filter", None)
    return None if filt is None else filt.belief


# ---- running a session ---------------------------------------------------------------

def run_session(env, agent, seed, on_step=None):
    """Play one session and return a list of per-track records. `on_step(record)` is
    called after each track, for live printing."""
    env.reset(seed=seed)
    agent.reset(seed=seed)
    records = []
    while not env.done:
        track = agent.act(env)
        choice = getattr(agent, "last_choice", None)
        result = env.step(track)
        agent.observe(track, result, learn=False)
        belief = agent_belief(agent)
        record = dict(
            t=len(records), track=int(track), cluster=int(env.catalog.cluster[track]),
            macro=Macro(choice.macro).name if choice is not None else None,
            feedback=result.feedback, reward=result.reward, z=int(result.info["z"]),
            shifted=bool(result.info["shifted"]), disliked=bool(result.info["disliked"]),
            belief=None if belief is None else np.array(belief, dtype=float),
        )
        records.append(record)
        if on_step:
            on_step(record)
    return records


def summarize(records):
    return dict(
        total=float(sum(r["reward"] for r in records)),
        skips=int(sum(r["feedback"].is_skip for r in records)),
        in_style=float(np.mean([r["cluster"] == r["z"] for r in records])),
        z_path=[r["z"] for r in records],
        clusters=[r["cluster"] for r in records],
    )


def path_text(z_path):
    """Compress a hidden-style path, e.g. [4]*10 + [7]*15 -> '4 ×10 → 7 ×15'."""
    runs = []
    for z in z_path:
        if runs and runs[-1][0] == z:
            runs[-1][1] += 1
        else:
            runs.append([z, 1])
    return " → ".join(f"{z} ×{n}" for z, n in runs)


# ---- modes ---------------------------------------------------------------------------

def watch(catalog, agent, profile="abrupt", seed=DEMO_SEED, show_truth=True, delay=0.0,
          out=print):
    labels = cluster_labels()
    env = ListenerEnv(catalog, profile, session_length=SESSION_LENGTH)
    out(Style.bold(f"Watching {TRAINED} with a simulated '{profile}' listener (seed {seed})"))
    out(Style.dim("belief: one bar per style cluster 0..7, taller = more likely"))
    out("")
    head = f"{'t':>2}  {'macro':<13} {'track played':<36} {'cl':>2}"
    head += f" {'want':>4}" if show_truth else ""
    out(Style.bold(f"{head}  {'feedback':<10} {'r':>5}   belief    guess"))

    def show(r):
        if show_truth and r["shifted"]:
            prev = records_seen[-1]["z"] if records_seen else "?"
            out(Style.bold(f"    ── the listener's hidden style just changed: {prev} → {r['z']} "
                           f"({labels[r['z']]}) ──"))
        b = r["belief"]
        guess = int(np.argmax(b))
        cl = f"{r['cluster']:>2}"
        if show_truth:
            cl = Style.good(cl) if r["cluster"] == r["z"] else cl
        line = f"{r['t']:>2}  {(r['macro'] or ''):<13} {fit(track_text(catalog, r['track']), 36)} {cl}"
        line += f" {r['z']:>4}" if show_truth else ""
        line += f"  {feedback_text(r['feedback'])} {r['reward']:>+5.1f}   {belief_bar(b)}  {guess} ({b[guess]:.0%})"
        out(line)
        records_seen.append(r)
        if delay:
            time.sleep(delay)

    records_seen = []
    summary = summarize(run_session(env, agent, seed, on_step=show))
    out("")
    out(Style.bold(f"Return {summary['total']:+.1f}   skips {summary['skips']}/{SESSION_LENGTH}   "
                   f"tracks in the wanted style {summary['in_style']:.0%}"))
    out(f"Hidden style path: {path_text(summary['z_path'])}   "
        + Style.dim("(" + "; ".join(f"{z} = {labels[z]}" for z in sorted(set(summary['z_path']))) + ")"))
    return summary


def make_agents(catalog, trained):
    agents = {name: cls(catalog) for name, cls in REFERENCE_AGENTS.items()}
    agents[TRAINED] = trained
    return {name: agents[name] for name in COMPARE_ORDER if name in agents}


def compare(catalog, trained, profile="abrupt", seed=DEMO_SEED, n_listeners=1, out=print):
    """Every agent on the same listener(s). Returns {agent: summary}."""
    if n_listeners < 1:
        raise ValueError("n_listeners must be at least 1")
    env = ListenerEnv(catalog, profile, session_length=SESSION_LENGTH)
    agents = make_agents(catalog, trained)
    results = {}
    if n_listeners == 1:
        env.reset(seed=seed)
        out(Style.bold(f"Same '{profile}' listener (seed {seed}) for every agent"))
        out(f"Hidden style path: {path_text(env.listener.z_path.tolist())}")
        out(Style.dim("cluster played per track; green = the style the listener wanted at that moment"))
        out("")
        out(Style.bold(f"{'agent':<28} {'return':>7} {'skips':>6} {'in style':>9}   clusters played"))
        for name, agent in agents.items():
            records = run_session(env, agent, seed)
            s = summarize(records)
            played = "".join(Style.good(str(c)) if c == z else str(c)
                             for c, z in zip(s["clusters"], s["z_path"]))
            out(f"{name:<28} {s['total']:>+7.1f} {s['skips']:>6} {s['in_style']:>9.0%}   {played}")
            results[name] = s
        return results
    out(Style.bold(f"{n_listeners} '{profile}' listeners (seeds {seed}..{seed + n_listeners - 1}), "
                   "the same ones for every agent"))
    out("")
    out(Style.bold(f"{'agent':<28} {'mean return':>12} {'skip rate':>10} {'in style':>9}"))
    for name, agent in agents.items():
        summaries = [summarize(run_session(env, agent, seed + k)) for k in range(n_listeners)]
        s = dict(total=float(np.mean([x["total"] for x in summaries])),
                 skip_rate=float(np.mean([x["skips"] for x in summaries])) / SESSION_LENGTH,
                 in_style=float(np.mean([x["in_style"] for x in summaries])))
        out(f"{name:<28} {s['total']:>+12.2f} {s['skip_rate']:>10.0%} {s['in_style']:>9.0%}")
        results[name] = s
    return results


def interactive(catalog, agent, input_fn=input, out=print):
    """You are the listener. Returns (total reward, history)."""
    labels = cluster_labels()
    clusters = pd.read_csv(ROOT / "data" / "clusters.csv").sort_values("cluster")
    out(Style.bold("You are the listener. Pick one of these styles in your head:"))
    for r in clusters.itertuples():
        out(f"  {r.cluster}  {r.description:<55} {Style.dim(r.top_genres)}")
    out("")
    out("Answer each track: e = early skip, s = late skip, c = complete, r = replay, l = like, "
        "q = quit.")
    out("Change your mind half-way through to see the agent recover.")
    out("")
    agent.reset(seed=0)
    rewards = RewardConfig()
    total = 0.0
    for t in range(SESSION_LENGTH):
        track = agent.act()
        choice = agent.last_choice
        out(f"{t:>2}  {Macro(choice.macro).name:<13} {fit(track_text(catalog, track), 44)} "
            f"cluster {choice.cluster} ({labels[choice.cluster]})")
        while True:
            key = input_fn("    your reaction [e/s/c/r/l/q]: ").strip().lower()
            if key in FEEDBACK_KEYS or key == "q":
                break
            out("    please type one of e, s, c, r, l or q")
        if key == "q":
            break
        feedback = FEEDBACK_KEYS[key]
        recent = [catalog.artist[tr] for tr, _ in agent.history[-rewards.artist_window:]]
        reward = rewards.feedback[feedback] + (rewards.artist_repeat if catalog.artist[track] in recent else 0.0)
        agent.observe(track, StepResult(feedback, reward, t == SESSION_LENGTH - 1, {}), learn=False)
        total += reward
        b = agent.belief
        guess = int(np.argmax(b))
        out(f"    reward {reward:+.1f}   belief {belief_bar(b)}   "
            f"my guess: you want cluster {guess} ({labels[guess]}), {b[guess]:.0%} sure")
    out("")
    out(Style.bold(f"Session over: {len(agent.history)} tracks, return {total:+.1f}"))
    return total, list(agent.history)


# ---- command line --------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="watch", choices=["watch", "compare", "interactive"])
    parser.add_argument("--profile", default="abrupt", choices=list(PROFILES))
    parser.add_argument("--seed", type=int, default=DEMO_SEED,
                        help=f"listener seed; held-out listeners start at {EVAL_SEED_BASE:,} "
                             f"(default {DEMO_SEED:,}: a typical Abrupt session, at the median return)")
    parser.add_argument("--listeners", type=int, default=1, help="compare: number of listeners to average over")
    parser.add_argument("--hide-truth", action="store_true", help="watch: hide the listener's hidden style")
    parser.add_argument("--delay", type=float, default=0.0, help="watch: seconds to pause after each track")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--retrain", action="store_true", help=f"retrain and overwrite {Q_PATH.name}")
    parser.add_argument("--episodes", type=int, default=20_000, help="training sessions if (re)training")
    args = parser.parse_args(argv)
    if args.listeners < 1:
        parser.error("--listeners must be at least 1")
    if args.no_color:
        Style.enabled = False

    catalog = Catalog.load()
    agent = load_agent(catalog, episodes=args.episodes, retrain=args.retrain)
    if args.mode == "watch":
        watch(catalog, agent, args.profile, args.seed, show_truth=not args.hide_truth, delay=args.delay)
    elif args.mode == "compare":
        compare(catalog, agent, args.profile, args.seed, n_listeners=args.listeners)
    else:
        try:
            interactive(catalog, agent)
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
