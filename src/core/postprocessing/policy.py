"""The limits a user sets on a portfolio, the same for every method.

``read_policy`` turns a request into one :class:`Policy`. ``conflicts`` says
before a run that no portfolio can meet it, and why. ``meet`` moves a finished
allocation as little as possible until it meets the limits.

Only limits that the request names count; a default of a gateway or a class is
not a limit. What no method can apply is listed in ``not_applied``, so that a
result does not claim it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: A finished portfolio has no smaller shares: they are rounding dust of a solver, and :func:`meet` removes them.
DUST = 1e-4
#: Below this a share is zero. Every other share is a holding for the limits.
ZERO = 1e-7
#: A holding counts towards the minimum number of positions from this share, as in the degeneracy guard.
COUNTS_FROM = 0.01
TOLERANCE = 1e-6
_SEARCH_SECONDS = 20


class PolicyConflict(ValueError):
    """The limits cannot be met, or a value is not a share."""


@dataclass(frozen=True)
class Policy:
    max_holdings: Optional[int] = None
    min_holdings: Optional[int] = None
    largest: float = 1.0
    smallest: float = 0.0
    top5: float = 1.0
    top10: float = 1.0
    sector_caps: Mapping[str, float] = field(default_factory=dict)
    sector_of: Mapping[str, str] = field(default_factory=dict)
    turnover: Optional[float] = None
    current: Mapping[str, float] = field(default_factory=dict)
    not_applied: Tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return bool(self.max_holdings or self.min_holdings or self.smallest or self.sector_caps
                    or self.turnover is not None or min(self.largest, self.top5, self.top10) < 1.0)

    def even_share(self, holdings: int) -> float:
        """The largest equal share that ``holdings`` positions may each have."""
        return min(self.largest, self.top5 / min(5, holdings), self.top10 / min(10, holdings))

    def possible_counts(self, assets: int) -> List[int]:
        """Numbers of positions with which the whole amount can be invested (sectors and turnover aside)."""
        most = min(assets, self.max_holdings or assets)
        return [m for m in range(max(self.min_holdings or 1, 1), most + 1)
                if m * self.even_share(m) >= 1 - 1e-9 and m * self.smallest <= 1 + 1e-9]

    def describe(self) -> Dict[str, Any]:
        """The limits in force, by name."""
        named = {
            "max_holdings": self.max_holdings, "min_holdings": self.min_holdings,
            "largest_position": self.largest if self.largest < 1 else None,
            "smallest_position": self.smallest or None,
            "top_5": self.top5 if self.top5 < 1 else None, "top_10": self.top10 if self.top10 < 1 else None,
            "sectors": dict(self.sector_caps) or None, "turnover": self.turnover,
        }
        return {name: value for name, value in named.items() if value is not None}


def _percent(share: float) -> str:
    return f"{100 * share:.2f}".rstrip("0").rstrip(".") + "%"


def _share(block: Mapping[str, Any], key: str, label: str) -> Optional[float]:
    value = block.get(key)
    if value is None or value == "":
        return None
    try:
        share = float(value)
    except (TypeError, ValueError):
        raise PolicyConflict(f"{label} is not a number: {value}.") from None
    if not 0 <= share <= 1:
        raise PolicyConflict(f"{label} must be between 0% and 100%.")
    return share


def _count(value: Any) -> Optional[int]:
    return int(value) if value not in (None, "") and int(value) > 0 else None


def _least(*values: Optional[float]) -> Optional[float]:
    given = [v for v in values if v is not None]
    return min(given) if given else None


def _listed(names: Sequence[str], most: int = 5) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def read_policy(request: Mapping[str, Any], symbols: Sequence[str]) -> Policy:
    """The policy of a request on these assets. Raises :class:`PolicyConflict` for a value that is no share."""
    config = request.get("constraints_config") or {}
    if not isinstance(config, Mapping):
        return Policy()

    def block(*names: str) -> Mapping[str, Any]:
        for name in names:
            found = config.get(name)
            if isinstance(found, Mapping) and found.get("enabled", True) is not False:
                return found
        return {}

    spread, sizing = block("concentration_limits"), block("position_sizing_rules", "position_sizing")
    sectors, change, borrowed = block("sector_constraints"), block("turnover_constraints"), block("leverage_constraints")
    not_applied: List[str] = []

    caps = {str(name): _share(sectors.get("sector_limits") or {}, name, f"The limit of the sector {name}")
            for name in (sectors.get("sector_limits") or {})}
    every = caps.pop("_default", None)  # one limit for every sector
    given = config.get("asset_metadata") or {}
    sector_of = {s: str(given[s]["sector"]) for s in symbols
                 if isinstance(given.get(s), Mapping) and given[s].get("sector")}
    if every is not None:
        caps = {**{sector: every for sector in set(sector_of.values())}, **caps}
    if caps or every is not None:
        missing = [s for s in symbols if s not in sector_of]
        if missing:
            not_applied.append(f"Sector limits do not count {_listed(missing)}: the request names no sector for "
                               f"{'it' if len(missing) == 1 else 'them'}.")
        caps = {sector: cap for sector, cap in caps.items() if cap is not None and sector in set(sector_of.values())}
    for key, label in (("industry_limits", "industry"), ("region_limits", "region"), ("market_cap_limits", "market value")):
        if sectors.get(key):
            not_applied.append(f"Limits by {label} are not applied by any method.")

    turnover = _share(change, "max_total_turnover", "The turnover limit")
    current = {str(s): float(w) for s, w in (change.get("current_weights") or {}).items() if w}
    if turnover is not None and not current:
        not_applied.append("The turnover limit needs the weights held today, and the request does not name them.")
        turnover = None
    if borrowed.get("allow_short_selling") or float(borrowed.get("max_gross_leverage") or 1) > 1:
        not_applied.append("Short positions and leverage are not used: every method returns a portfolio of "
                           "bought positions without borrowed money.")

    cardinality = block("cardinality")
    return Policy(
        max_holdings=_least(_count(request.get("max_assets") or request.get("maxAssets")),
                            _count(cardinality.get("max_assets")), _count(spread.get("max_active_positions"))),
        min_holdings=_count(spread.get("min_active_positions")),
        largest=_least(1.0, _share(spread, "max_single_position", "The largest position"),
                       _share(sizing, "max_position_size", "The largest position")),
        smallest=max(_share(spread, "min_single_position", "The smallest position") or 0.0,
                     _share(sizing, "min_position_size", "The smallest position") or 0.0),
        top5=_least(1.0, _share(spread, "max_top_5_total", "The limit for the top 5")),
        top10=_least(1.0, _share(spread, "max_top_10_total", "The limit for the top 10")),
        sector_caps=caps, sector_of=sector_of, turnover=turnover, current=current, not_applied=tuple(not_applied),
    )


def conflicts(policy: Policy, symbols: Sequence[str], target: Optional[int] = None) -> List[str]:
    """Why no portfolio of these assets can meet the policy; empty when one can.

    ``target``: the number of holdings a method is set to choose, if it has such a setting.
    """
    assets = len(symbols)
    most = min(assets, policy.max_holdings or assets)
    found: List[str] = []
    if target and policy.max_holdings and target > policy.max_holdings:
        found.append(f"The method is set to {target} holdings, but the portfolio may hold at most {policy.max_holdings}.")
    if target and policy.min_holdings and target < policy.min_holdings:
        found.append(f"The method is set to {target} holdings, but the portfolio must hold at least {policy.min_holdings}.")
    if not policy.active:
        return found
    if policy.min_holdings and policy.min_holdings > most:
        found.append(f"At least {policy.min_holdings} positions are asked for, but at most {most} are possible.")
    elif not policy.possible_counts(assets):
        limits = [text for text, on in (
            (f"largest position {_percent(policy.largest)}", policy.largest < 1),
            (f"top 5 together {_percent(policy.top5)}", policy.top5 < 1),
            (f"top 10 together {_percent(policy.top10)}", policy.top10 < 1),
            (f"smallest position {_percent(policy.smallest)}", policy.smallest > 0)) if on]
        fewest = next(iter(Policy(largest=policy.largest, top5=policy.top5, top10=policy.top10,
                                  smallest=policy.smallest).possible_counts(1000)), None)
        need = (f"They need at least {fewest} positions, and at most {most} are possible here."
                if fewest and fewest > most else "No number of positions meets all of them.")
        found.append(f"The limits ({', '.join(limits)}) cannot be met with {most} positions. {need}")
    # Without sectors and turnover, equal shares prove that a portfolio exists.
    if found or not (policy.sector_caps or policy.turnover is not None):
        return found
    try:
        possible = _choose(np.zeros(assets), np.zeros(assets), policy, list(symbols)) is not None
    except TimeoutError:
        possible = True  # not decided; the final step says whether the limits are met
    if not possible:
        parts = [text for text, on in (
            ("the sector limits (" + ", ".join(f"{s} {_percent(c)}" for s, c in sorted(policy.sector_caps.items())) + ")",
             policy.sector_caps),
            (f"a turnover of at most {_percent(policy.turnover or 0)} from the weights held today",
             policy.turnover is not None)) if on]
        found.append(f"No portfolio of these {assets} assets meets all limits. Relax {' or '.join(parts) or 'one of them'}.")
    return found


def violations(weights: Mapping[str, float], policy: Policy) -> List[str]:
    """The limits this allocation does not meet, in words."""
    held = {s: float(w) for s, w in weights.items() if w and float(w) > ZERO}
    ordered = sorted(held.values(), reverse=True)
    out: List[str] = []

    def above(what: str, value: float, limit: float) -> None:
        if value > limit + TOLERANCE:
            out.append(f"{what} {_percent(value)}, the limit is {_percent(limit)}")

    if policy.max_holdings and len(held) > policy.max_holdings:
        out.append(f"{len(held)} positions, at most {policy.max_holdings} are allowed")
    counted = sum(w >= COUNTS_FROM - TOLERANCE for w in ordered)
    if policy.min_holdings and counted < policy.min_holdings:
        out.append(f"{counted} positions, at least {policy.min_holdings} are asked for")
    if ordered:
        above("largest position", ordered[0], policy.largest)
        above("top 5 together", sum(ordered[:5]), policy.top5)
        above("top 10 together", sum(ordered[:10]), policy.top10)
        if ordered[-1] < policy.smallest - TOLERANCE:
            out.append(f"smallest position {_percent(ordered[-1])}, the limit is {_percent(policy.smallest)}")
    for sector, cap in sorted(policy.sector_caps.items()):
        above(f"sector {sector}", sum(w for s, w in held.items() if policy.sector_of.get(s) == sector), cap)
    if policy.turnover is not None:
        above("turnover", sum(abs(held.get(s, 0.0) - policy.current.get(s, 0.0))
                              for s in set(held) | set(policy.current)), policy.turnover)
    return out


def floor_of(policy: Policy) -> float:
    """The smallest share of a holding that counts towards the minimum number of positions."""
    return max(policy.smallest, COUNTS_FROM if policy.min_holdings else 0.0)


def without_dust(weights: Mapping[str, float]) -> Dict[str, float]:
    """The same portfolio without shares up to ``DUST``; the others grow by what these were."""
    given = {s: max(float(w or 0.0), 0.0) for s, w in weights.items()}
    kept = sum(w for w in given.values() if w > DUST)
    if kept <= 0 or all(w > DUST or w == 0 for w in given.values()):
        return dict(weights)
    return {s: w * sum(given.values()) / kept if w > DUST else 0.0 for s, w in given.items()}


class LimitsProgram:
    """The limits as rows of a mixed-integer linear program.

    The columns are the shares ``w``, the holdings ``z`` (0 or 1), with a minimum
    number of positions the ones ``y`` that count towards it, with a ``target`` the
    trades ``d`` from it, and what the usual linear forms of "the k largest
    together" and of the turnover need.
    """

    def __init__(self, policy: Policy, symbols: Sequence[str], target: Optional[np.ndarray] = None) -> None:
        n = len(symbols)
        self.policy = policy
        self.counts = policy.possible_counts(n)
        tops = [(k, cap) for k, cap in ((5, policy.top5), (10, policy.top10)) if cap < 1]
        turnover, trades = policy.turnover is not None, n if target is not None else 0
        counted = n if policy.min_holdings else 0
        self.size = 2 * n + counted + trades + len(tops) * (n + 1) + (n if turnover else 0)
        self.w, self.z, self.y = slice(0, n), slice(n, 2 * n), slice(2 * n, 2 * n + counted)
        self.d = slice(2 * n + counted, 2 * n + counted + trades)
        #: Without a limit that counts holdings the program is linear.
        self.integral = bool(policy.max_holdings or policy.min_holdings or policy.smallest)
        self._rows: List[np.ndarray] = []
        self._low: List[np.ndarray] = []
        self._high: List[np.ndarray] = []
        self.lower = np.zeros(self.size)
        w, z, d, eye, start = self.w, self.z, self.d, np.eye(n), 2 * n + counted + trades
        if not self.counts:
            return
        self.add([(w, np.ones((1, n)))], 1, 1)
        self.add([(w, eye), (z, -policy.largest * eye)], -np.inf, 0)
        self.add([(w, eye), (z, -policy.smallest * eye)], 0, np.inf)
        self.add([(z, np.ones((1, n)))], self.counts[0], self.counts[-1])
        if counted:
            self.add([(w, eye), (self.y, -floor_of(policy) * eye)], 0, np.inf)
            self.add([(z, eye), (self.y, -eye)], 0, np.inf)
            self.add([(self.y, np.ones((1, n)))], policy.min_holdings, np.inf)
        if target is not None:
            self.add([(d, eye), (w, -eye)], -target, np.inf)
            self.add([(d, eye), (w, eye)], target, np.inf)
        for k, cap in tops:
            level, over = slice(start, start + 1), slice(start + 1, start + 1 + n)
            self.lower[level] = -np.inf
            self.add([(level, np.full((1, 1), k)), (over, np.ones((1, n)))], -np.inf, cap)
            self.add([(over, eye), (level, np.ones((n, 1))), (w, -eye)], 0, np.inf)
            start += n + 1
        for sector, cap in policy.sector_caps.items():
            self.add([(w, np.array([[float(policy.sector_of.get(s) == sector) for s in symbols]]))], -np.inf, cap)
        if turnover:
            moved = slice(start, start + n)
            today = np.array([float(policy.current.get(s, 0.0)) for s in symbols])
            sold = sum(weight for s, weight in policy.current.items() if s not in set(symbols))
            self.add([(moved, eye), (w, -eye)], -today, np.inf)
            self.add([(moved, eye), (w, eye)], today, np.inf)
            self.add([(moved, np.ones((1, n)))], -np.inf, policy.turnover - sold)

    def add(self, parts, low, high) -> None:
        count = max(np.atleast_2d(block).shape[0] for _, block in parts)
        row = np.zeros((count, self.size))
        for where, matrix in parts:
            row[:, where] = matrix
        self._rows.append(row)
        self._low.append(np.broadcast_to(np.asarray(low, float), count))
        self._high.append(np.broadcast_to(np.asarray(high, float), count))

    def solve(self, cost: np.ndarray, seconds: float, relaxed: bool = False):
        """The result of HiGHS for the smallest ``cost``; ``relaxed`` lets the holdings be fractions, which gives a bound."""
        from scipy.optimize import Bounds, LinearConstraint, milp

        upper, integer = np.full(self.size, np.inf), np.zeros(self.size)
        for block in (self.w, self.z, self.y):
            upper[block] = 1.0
        if self.integral and not relaxed:
            integer[self.z], integer[self.y] = 1, 1
        rows = LinearConstraint(np.vstack(self._rows), np.concatenate(self._low), np.concatenate(self._high))
        return milp(cost, constraints=rows, integrality=integer, bounds=Bounds(self.lower, upper), options={"time_limit": seconds})

    def chosen(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The holdings of a solution, and the smallest share of each asset among them."""
        held = x[self.z] > 0.5
        floors = np.full(held.size, self.policy.smallest)
        if self.policy.min_holdings:
            floors[x[self.y] > 0.5] = floor_of(self.policy)
        return held, floors


def _choose(target: np.ndarray, score: np.ndarray, policy: Policy, symbols: List[str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The compliant portfolio that needs the smallest trades from ``target`` with the smallest share of each asset in it, or None.

    Raises ``TimeoutError`` when the search ends without an answer. Among equal
    choices the assets with the higher ``score`` are held.
    """
    n = len(symbols)
    program = LimitsProgram(policy, symbols, target)
    if not program.counts:
        return None
    order = np.empty(n)
    order[np.argsort(-np.asarray(score, float), kind="stable")] = np.arange(n)
    cost = np.zeros(program.size)
    cost[program.d], cost[program.w] = 1.0, 1e-5 * order / n
    result = program.solve(cost, _SEARCH_SECONDS)
    if result.x is None:
        if result.status == 1:
            raise TimeoutError("no portfolio within the limits was found in the time allowed for the search")
        return None
    held, floors = program.chosen(result.x)
    return np.where(held, np.clip(result.x[program.w], 0.0, None), 0.0), floors


def limits_on(shares, policy: Policy, names: Sequence[str], floor, total=1.0) -> list:
    """The convex limits of the policy on a cvxpy vector ``shares`` of the holdings ``names``.

    ``floor`` is the smallest share, one for all or one for each of them.
    ``total`` is the invested amount the shares are measured against: 1, or an
    expression when the amount is itself a variable.
    """
    import cvxpy as cp

    out = [shares >= floor * total, shares <= policy.largest * total]
    out += [cp.sum_largest(shares, k) <= cap * total for k, cap in ((5, policy.top5), (10, policy.top10))
            if cap < 1 and len(names) > k]
    for sector, cap in policy.sector_caps.items():
        members = [i for i, s in enumerate(names) if policy.sector_of.get(s) == sector]
        if members:
            out.append(cp.sum(shares[members]) <= cap * total)
    if policy.turnover is not None:
        today = np.array([float(policy.current.get(s, 0.0)) for s in names])
        sold = sum(weight for s, weight in policy.current.items() if s not in set(names))
        out.append(cp.norm1(shares - today * total) <= (policy.turnover - sold) * total)
    return out


def _closest(target: np.ndarray, policy: Policy, names: List[str], floors: np.ndarray) -> Optional[np.ndarray]:
    """The compliant shares of these holdings with the least squared distance to ``target``."""
    import cvxpy as cp

    shares = cp.Variable(len(names))
    try:
        cp.Problem(cp.Minimize(cp.sum_squares(shares - target)),
                   [cp.sum(shares) == 1, *limits_on(shares, policy, names, floors)]).solve()
    except Exception as exc:  # noqa: BLE001 - the caller keeps the shares of the exact search
        logger.warning("[POLICY] closest shares not found: %s", exc)
        return None
    if shares.value is None:
        return None
    found = np.clip(shares.value, 0.0, None)
    return found / found.sum()


def meet(weights: Mapping[str, float], policy: Policy, symbols: Sequence[str],
         score: Optional[Mapping[str, float]] = None) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """The allocation nearest to ``weights`` that meets the policy, and a report.

    The holdings are the ones with the smallest trades, the shares the closest
    ones on these holdings. An allocation that meets the policy is returned as
    it is, apart from rounding dust. When no portfolio meets the policy, the
    allocation is returned as it is and the report says ``met: False``.
    """
    symbols, weights = list(symbols), without_dust(weights)
    before = violations(weights, policy)
    report: Dict[str, Any] = {"limits": policy.describe(), "met": not before, "changed": False,
                              "not_applied": list(policy.not_applied)}
    if not before:
        return dict(weights), report
    report["before"] = before
    target = np.array([max(float(weights.get(s) or 0.0), 0.0) for s in symbols])
    target = target / target.sum() if target.sum() > 0 else target
    try:
        chosen = _choose(target, np.array([float((score or {}).get(s, 0.0)) for s in symbols]), policy, symbols)
    except TimeoutError as exc:
        report["reason"] = f"The limits are not met: {exc}."
        return dict(weights), report
    if chosen is None:
        report["reason"] = " ".join(conflicts(policy, symbols)) or "No portfolio of these assets meets all limits."
        return dict(weights), report
    chosen, floors = chosen
    kept = [i for i in range(len(symbols)) if chosen[i] > 0]
    shares = _closest(target[kept], policy, [symbols[i] for i in kept], floors[kept])
    final = {s: 0.0 for s in symbols}
    for position, i in enumerate(kept):
        final[symbols[i]] = float(chosen[i] if shares is None else shares[position])
    if shares is not None and violations(final, policy):
        final = {s: float(chosen[i]) for i, s in enumerate(symbols)}
    report.update(
        met=not violations(final, policy), changed=True,
        added=sorted(symbols[i] for i in kept if target[i] == 0),
        dropped=sorted(symbols[i] for i in range(len(symbols)) if target[i] > 0 and final[symbols[i]] == 0),
        moved=float(np.abs(np.array([final[s] for s in symbols]) - target).sum() / 2),
    )
    return final, report
