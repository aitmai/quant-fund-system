"""Single-position long-only strategies with session-based entry and exit."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_FLOOR

from src.backtest import InputError


def number(value, low, high):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise InputError("Check the numeric fields and their limits.") from None
    if not result.is_finite() or not Decimal(str(low)) <= result <= high:
        raise InputError("Check the numeric fields and their limits.")
    return result


def text_field(value, limit):
    value = (value or "").strip()
    if not value or len(value) > limit or "\x00" in value:
        raise InputError("Enter a strategy name and both Chinese and English descriptions.")
    return value


def strategy_fields(form):
    rank = number(form.get("pick_rank", 1), 1, 100)
    if rank != int(rank):
        raise InputError("Rank must be a whole number.")
    rule = form.get("signal_rule", "previous_ml")
    entry = form.get("entry_time", "open")
    exit_time = form.get("exit_time", "close")
    if rule not in ("previous_ml", "confirmed_ml"):
        raise InputError("Choose a valid ranking signal.")
    if entry not in ("open", "close") or exit_time not in ("open", "close"):
        raise InputError("Choose the open or close for each order.")
    holding = number(form.get("holding_days", 0), 0, 2147483647)
    if holding != int(holding):
        raise InputError("Holding days must be a whole number.")
    if not holding and (entry, exit_time) != ("open", "close"):
        raise InputError("Only open-to-close trades can use zero days. Choose at least one trading day.")
    return dict(
        signal_rule=rule, entry_time=entry, exit_time=exit_time, holding_days=int(holding),
        name=text_field(form.get("name"), 80),
        description_zh=text_field(form.get("description_zh"), 800),
        description_en=text_field(form.get("description_en"), 800),
        pick_rank=int(rank),
        allocation_pct=number(form.get("allocation_pct", 100), 0.01, 100),
        min_probability_pct=number(form.get("min_probability_pct", 0), 0, 100),
        trend_filter=form.get("trend_filter") == "on",
    )


@dataclass(frozen=True)
class Settings:
    start: date
    end: date
    strategy_id: str
    name: str
    capital: Decimal
    fee_bps: Decimal
    slippage_bps: Decimal
    price_only: bool
    sell_fee_bps: Decimal
    minimum_fee: Decimal
    volume_pct: Decimal

    @classmethod
    def parse(cls, form):
        try:
            start = date.fromisoformat(form.get("start_date", ""))
            end = date.fromisoformat(form.get("end_date", ""))
        except ValueError:
            raise InputError("Enter valid start and end dates.") from None
        if start > end:
            raise InputError("The start date must not be after the end date.")
        if not form.get("strategy_id"):
            raise InputError("Select a strategy first.")
        if form.get("factors", "all") not in ("all", "price"):
            raise InputError("Invalid factor selection.")
        name = form.get("run_name", "").strip()
        if len(name) > 80 or "\x00" in name:
            raise InputError("Use up to 80 characters for the run name.")
        fee = number(form.get("fee_bps", "0.11"), 0, 1000)
        return cls(start, end, form["strategy_id"], name,
                   number(form.get("capital", 100000), 1, 10**12),
                   fee, number(form.get("slippage_bps", 1), 0, 1000),
                   form.get("factors") == "price",
                   number(form.get("sell_fee_bps", fee), 0, 1000),
                   number(form.get("minimum_fee", 0), 0, 1000000),
                   number(form.get("volume_pct", 1), 0.01, 100))


@dataclass(frozen=True)
class Position:
    ticker: str
    signal_date: date
    entry_date: date
    exit_index: int
    shares: int
    requested: int
    basis: Decimal  # Total purchase outlay including the entry fee.


def _entry_filter(signal, earlier, strategy):
    if not signal:
        return "No prior rank"
    ticker, prob, above = signal
    if strategy["signal_rule"] == "confirmed_ml" and (not earlier or earlier[0] != ticker):
        return "Rank not confirmed"
    if Decimal(str(prob)) * 100 < strategy["min_probability_pct"]:
        return "Below threshold"
    if strategy["trend_filter"] and not above:
        return "Trend filter"
    return None


def _affordable(budget, price, fee, minimum):
    """Both the percentage charge and the fee floor must fit within the budget."""
    limit = min(budget / (1 + fee), budget - minimum)
    return max(0, int((limit / price).to_integral_value(rounding=ROUND_FLOOR)))


def simulate(sessions, picks, prices, strategy, settings, *, volumes, previous_session=None):
    """The first date is the session preceding the first simulated trade.

    previous_session is the extra calendar session before that first signal,
    used only for two-day confirmation. Never backfill from an older pick.
    """
    cash = previous_nav = peak = settings.capital
    fee = settings.fee_bps / 10000
    slip = settings.slippage_bps / 10000
    trades = wins = flat_days = 0
    drawdown = total_fees = total_slippage = Decimal(0)
    reduced = 0
    ledger = []
    position = None
    for index, (prev, day) in enumerate(zip(sessions, sessions[1:])):
        if prev >= day or (index == 0 and previous_session and previous_session >= prev):
            raise InputError("Signal dates must precede the trading session.")
        signal = picks.get(prev)
        ticker, prob, _ = signal if signal else (None, None, False)
        earlier = sessions[index - 1] if index else previous_session
        reason = None
        buy = sell = Decimal(0)
        fills = []
        for event, column in (("open", 0), ("close", 1)):
            if position and position.exit_index == index and event == strategy["exit_time"]:
                quote = prices.get((day, position.ticker), (None, None))[column]
                if not quote or quote <= 0:
                    if event == "open":
                        raise InputError("A scheduled sale has no opening price. Repair missing bars and retry.")
                    raise InputError("A purchased stock has no closing price. Repair missing bars and retry.")
                sell = quote * (1 - slip)
                amount = sell * position.shares
                cost = max(settings.minimum_fee, amount * settings.sell_fee_bps / 10000)
                cash += amount - cost
                if cash <= 0:
                    raise InputError("Sale fees exhausted the account. Check costs and capital.")
                total_fees += cost
                total_slippage += (quote - sell) * position.shares
                trades += 1
                wins += int(amount - cost > position.basis)
                fills.append(("sell", event, position, sell, cost, quote))
                position = None
                # Never reuse sale proceeds at the same auction. A later
                # close entry after an open exit is a separate event.
                continue
            if event != strategy["entry_time"] or position:
                continue
            reason = _entry_filter(signal, picks.get(earlier), strategy)
            if reason:
                continue
            # Size before seeing the auction. A lower fill never increases the order.
            reference = prices.get((prev, ticker), (None, None))[1]
            volume = volumes.get((prev, ticker))
            if not reference or reference <= 0 or not volume or volume <= 0:
                reason = "Missing prior price or volume"
                continue
            budget = cash * strategy["allocation_pct"] / 100
            requested = _affordable(budget, reference * (1 + slip), fee, settings.minimum_fee)
            cap = int(volume * settings.volume_pct / 100)
            if not cap or not requested:
                reason = "Volume limit" if not cap else "Insufficient cash"
                continue
            quote = prices.get((day, ticker), (None, None))[column]
            if not quote or quote <= 0:
                reason = "No opening price" if event == "open" else "No closing price"
                continue
            execution = quote * (1 + slip)
            qty = min(requested, cap, _affordable(budget, execution, fee, settings.minimum_fee))
            if not qty:
                reason = "Insufficient cash"
                continue
            reduced += int(qty < requested)
            buy = execution
            amount = buy * qty
            cost = max(settings.minimum_fee, amount * fee)
            position = Position(ticker, prev, day, index + strategy["holding_days"], qty, requested, amount + cost)
            cash -= position.basis
            total_fees += cost
            total_slippage += (buy - quote) * qty
            fills.append(("buy", event, position, buy, cost, quote))

        market_value = Decimal(0)
        if position:
            closing = prices.get((day, position.ticker), (None, None))[1]
            if not closing or closing <= 0:
                raise InputError("A purchased stock has no closing price. Repair missing bars and retry.")
            market_value = position.shares * closing
        elif not fills:
            flat_days += 1
        nav = cash + market_value
        peak = max(peak, nav)
        drawdown = min(drawdown, (nav / peak - 1) * 100)
        ledger.append(dict(
            day=day, signal_date=prev, ticker=ticker, probability=prob, reason=reason,
            fills=fills, held_ticker=position.ticker if position else None,
            held_qty=position.shares if position else 0, market_value=market_value,
            qty=fills[0][2].shares if fills else 0, buy=buy, sell=sell,
            nav=nav, daily=(nav / previous_nav - 1) * 100,
            cumulative=(nav / settings.capital - 1) * 100,
        ))
        previous_nav = nav
    if not ledger:
        raise InputError("No trading sessions in this range.")
    summary = dict(
        sessions=len(ledger), trades=trades, skipped=flat_days,
        ending_nav=float(ledger[-1]["nav"]), total_return=float(ledger[-1]["cumulative"]),
        drawdown=float(drawdown), win_rate=100 * wins / trades if trades else None,
        total_fees=float(total_fees), total_slippage=float(total_slippage), reduced_orders=reduced,
        total_cost=float(total_fees + total_slippage), open_ticker=position.ticker if position else None,
        open_shares=position.shares if position else 0,
        open_value=float(ledger[-1]["market_value"]),
    )
    return ledger, summary
