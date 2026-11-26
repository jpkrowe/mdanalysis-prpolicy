# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "polars>=1.0",
#     "altair>=5",
#     "pyarrow",
#     "tzdata",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="MDAnalysis stale PR analysis")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import altair as alt
    import datetime as dt
    import io
    import urllib.request
    from pathlib import Path

    # The data's timestamps are UTC; the in-browser (Pyodide) build only has time zone data if this is imported.
    import tzdata  # noqa: F401

    # Applies to every chart:
    # * "Save as PNG" (in the ⋯ menu) exports at 1× screen size by default; render at 4×.
    # * Larger text than Vega-Lite's defaults (10–11 px), so exported charts stay readable.
    @alt.theme.register("hires_png", enable=True)
    def _hires_png():
        return {
            "usermeta": {"embedOptions": {"scaleFactor": 4}},
            "config": {
                "axis": {"labelFontSize": 13, "titleFontSize": 14},
                "legend": {"labelFontSize": 13, "titleFontSize": 14, "symbolSize": 120, "labelLimit": 400},
                "title": {"fontSize": 17, "subtitleFontSize": 14},
                "text": {"fontSize": 13},
            },
        }

    return Path, alt, dt, io, mo, pl, urllib


@app.cell
def _(mo):
    mo.md("""
    # MDAnalysis pull requests: evidence for a stale-PR policy

    This notebook investigates the the *Stale PR policy*.
    It addresses three questions:

    1. **How big is the problem?** How many PRs are open, and how long have they been idle?
    2. **How long do PRs that get merged sit idle?** The longest stretch without activity
       that merged PRs went through, and how many a stale policy would have caught.
    3. **Is there a point of no return?** After how long idle does a PR
       become unlikely to be merged?

    **Activity** here means a commit, a comment, a review or a force-push. This is close to what
    [`actions/stale`](https://github.com/actions/stale) watches, though the action also
    counts label changes and edits.

    Data fetched from Github on 2026-11-23 at 12:41 UTC
    """)
    return


@app.cell
def _(Path, dt, io, mo, pl, urllib):
    # A local path when run normally; a URL next to the page when exported with html-wasm.
    data_dir = mo.notebook_location() / "data"

    def _read_bytes(name):
        if isinstance(data_dir, Path):
            return (data_dir / name).read_bytes()
        with urllib.request.urlopen(str(data_dir / name)) as _resp:
            return _resp.read()

    try:
        _fetched_at = _read_bytes("FETCHED_AT").decode()
    except Exception:
        _fetched_at = None
    mo.stop(
        _fetched_at is None,
        mo.md(f"No data in `{data_dir}`. Run `uv run fetch_pr_data.py` first.").callout("warn"),
    )
    prs_raw = pl.read_parquet(io.BytesIO(_read_bytes("prs.parquet")))
    events_raw = pl.read_parquet(io.BytesIO(_read_bytes("events.parquet")))
    # Measure everything relative to when the data was fetched, so results are reproducible.
    NOW = dt.datetime.fromisoformat(_fetched_at.strip().replace("Z", "+00:00"))
    return NOW, events_raw, prs_raw


@app.cell
def _(prs_raw):
    years = sorted(prs_raw["created_at"].dt.year().unique().to_list())
    return (years,)


@app.cell
def _(mo, years):
    since_year = mo.ui.slider(
        start=years[0], stop=years[-1], value=years[0], label="Only PRs opened in or after", show_value=True
    )
    exclude_bots = mo.ui.checkbox(value=True, label="Exclude bot PRs (dependabot, pre-commit-ci, …)")
    stale_days = mo.ui.slider(start=7, stop=180, step=1, value=30, label="Stale after (days idle)", show_value=True)
    auto_close = mo.ui.switch(value=True, label="Auto-close stale PRs")
    close_days = mo.ui.slider(start=0, stop=60, step=1, value=7, label="Closed after stale for (days)", show_value=True)
    mo.vstack(
        [
            mo.md(
                "## Settings\nThese apply to every section below. Turn off **auto-close** to model a policy "
                "that only labels PRs stale and never closes them."
            ),
            mo.hstack([since_year, exclude_bots], justify="start"),
            mo.hstack([stale_days, auto_close, close_days], justify="start"),
        ]
    )
    return auto_close, close_days, exclude_bots, since_year, stale_days


@app.cell
def _(auto_close, close_days, stale_days):
    # Day (of idleness) at which a PR would be closed, or None if the policy never closes PRs.
    close_at = stale_days.value + close_days.value if auto_close.value else None
    return (close_at,)


@app.cell
def _(NOW, exclude_bots, pl, prs_raw, since_year):
    BOT_LOGINS = {"dependabot", "pre-commit-ci", "github-actions", "renovate", "allcontributors"}
    CORE = ["OWNER", "MEMBER", "COLLABORATOR"]

    _now = pl.lit(NOW)
    prs = (
        prs_raw.with_columns(
            outcome=pl.when(pl.col("merged_at").is_not_null())
            .then(pl.lit("merged"))
            .when(pl.col("state") == "CLOSED")
            .then(pl.lit("closed unmerged"))
            .otherwise(pl.lit("open")),
            end_at=pl.coalesce("merged_at", "closed_at", _now),
            is_bot=pl.col("author").is_in(list(BOT_LOGINS)) | pl.col("author").str.ends_with("[bot]"),
            author_type=pl.when(pl.col("author_association").is_in(CORE))
            .then(pl.lit("core / member"))
            .when(pl.col("author_association") == "FIRST_TIME_CONTRIBUTOR")
            .then(pl.lit("first-time contributor"))
            .otherwise(pl.lit("other contributor")),
            year=pl.col("created_at").dt.year(),
            size=pl.col("additions") + pl.col("deletions"),
        )
        .with_columns(
            lifetime_days=(pl.col("end_at") - pl.col("created_at")).dt.total_seconds() / 86400,
            age_days=(_now - pl.col("created_at")).dt.total_seconds() / 86400,
        )
        .filter(pl.col("year") >= since_year.value)
    )
    if exclude_bots.value:
        prs = prs.filter(~pl.col("is_bot"))
    return (prs,)


@app.cell
def _(NOW, events_raw, pl, prs):
    # Inactivity gaps: for each PR, the timeline is
    #   created -> commits/comments/reviews/force-pushes (clipped to the PR's open window) -> merged/closed/now
    # and a "gap" is the time between consecutive points.
    _ends = prs.select("number", "created_at", "end_at")
    _ev = (
        events_raw.join(_ends, on="number")
        .filter(pl.col("at") <= pl.col("end_at"))
        # commits authored before the PR was opened count as activity at opening
        .with_columns(at=pl.max_horizontal("at", "created_at"))
        .select("number", "at")
    )
    _starts = _ends.select("number", at=pl.col("created_at"))
    _stops = _ends.select("number", at=pl.col("end_at"))

    _last = pl.concat([_starts, _ev]).group_by("number").agg(last_activity=pl.col("at").max())
    _gaps = (
        pl.concat([_starts, _ev, _stops])
        .sort("number", "at")
        .with_columns(gap=pl.col("at").diff().over("number").dt.total_seconds() / 86400)
        .group_by("number")
        .agg(max_gap_days=pl.col("gap").max().fill_null(0))
    )
    prs_g = (
        prs.join(_gaps, on="number", how="left")
        .join(_last, on="number", how="left")
        .with_columns(
            idle_days=(pl.lit(NOW) - pl.col("last_activity")).dt.total_seconds() / 86400,
            idle_updated_days=(pl.lit(NOW) - pl.col("updated_at")).dt.total_seconds() / 86400,
        )
    )
    return (prs_g,)


@app.cell
def _(NOW, mo, prs_g):
    _c = prs_g["outcome"].value_counts().sort("outcome")
    _d = dict(zip(_c["outcome"], _c["count"]))
    _total = prs_g.height
    mo.vstack(
        [
            mo.md(f"## 1. Overview\nData fetched **{NOW:%Y-%m-%d}**. {_total} PRs in the current selection."),
            mo.hstack(
                [
                    mo.stat(f"{_d.get('merged', 0)}", label="Merged", caption=f"{_d.get('merged', 0) / _total:.0%} of all"),
                    mo.stat(
                        f"{_d.get('closed unmerged', 0)}",
                        label="Closed without merge",
                        caption=f"{_d.get('closed unmerged', 0) / _total:.0%} of all",
                    ),
                    mo.stat(f"{_d.get('open', 0)}", label="Open now", caption=f"{_d.get('open', 0) / _total:.0%} of all"),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell
def _(alt, pl, prs_g):
    # Open-PR backlog over time: number of PRs open at the start of each month.
    _months = pl.datetime_range(
        prs_g["created_at"].min().replace(day=1, hour=0, minute=0, second=0, microsecond=0),
        prs_g["end_at"].max(),
        interval="1mo",
        time_zone="UTC",
        eager=True,
    ).alias("month")
    _backlog = (
        pl.DataFrame(_months)
        .join(prs_g.select("created_at", "end_at", "outcome"), how="cross")
        .filter((pl.col("created_at") <= pl.col("month")) & (pl.col("end_at") > pl.col("month")))
        .group_by("month", "outcome")
        .len()
    )
    # Every month needs a row for every outcome (0 if none), or the stacked areas leave gaps.
    _backlog = (
        pl.DataFrame(_months)
        .join(pl.DataFrame({"outcome": ["merged", "closed unmerged", "open"]}), how="cross")
        .join(_backlog, on=["month", "outcome"], how="left")
        .with_columns(pl.col("len").fill_null(0))
        .sort("month")
    )
    alt.Chart(
        _backlog,
        title=alt.Title(
            "Open PR backlog over time, split by eventual outcome",
            subtitle=[
                "Height: number of PRs that were open on the 1st of each month.",
                "Colour: what eventually happened to those PRs (grey = still open today).",
            ],
        ),
    ).mark_area().encode(
        x=alt.X("month:T", title=None),
        y=alt.Y("len:Q", title="PRs open at start of month"),
        color=alt.Color(
            "outcome:N",
            title="Eventual outcome",
            scale=alt.Scale(domain=["merged", "closed unmerged", "open"], range=["#f58518", "#4c78a8", "#9d9d9d"]),
        ),
        tooltip=[alt.Tooltip("month:T", format="%b %Y"), "outcome:N", alt.Tooltip("len:Q", title="PRs")],
    ).properties(width="container", height=280)
    return


@app.cell
def _(close_at, mo, pl, prs_g, stale_days):
    open_prs = prs_g.filter(pl.col("outcome") == "open")
    _s = stale_days.value
    _n = open_prs.height
    _stale = open_prs.filter(pl.col("idle_days") >= _s)
    _year = open_prs.filter(pl.col("idle_days") >= 365)
    _linked = _stale.filter(pl.col("linked_issues").list.len() > 0)
    _drafts = _stale.filter(pl.col("is_draft"))
    mo.vstack(
        [
            mo.md("## 2. Open PRs: how stale are they?"),
            mo.hstack(
                [
                    mo.stat(f"{_n}", label="Open PRs"),
                    mo.stat(f"{_stale.height}", label=f"Idle ≥ {_s} days", caption=f"{_stale.height / max(_n, 1):.0%} of open"),
                    *(
                        [
                            mo.stat(
                                f"{(_k := open_prs.filter(pl.col('idle_days') >= close_at).height)}",
                                label=f"Would be closed now (≥ {close_at} d)",
                                caption=f"{_k / max(_n, 1):.0%} of open",
                            )
                        ]
                        if close_at is not None
                        else []
                    ),
                    mo.stat(f"{_year.height}", label="Idle ≥ 1 year", caption=f"{_year.height / max(_n, 1):.0%} of open"),
                ],
                justify="start",
            ),
            mo.md(
                f"""
                Of the **{_stale.height}** stale open PRs, **{_linked.height}** are linked to an issue
                (via "closes #…"), so they may be blocking someone else from picking that issue up,
                and **{_drafts.height}** are drafts (exempt if the draft exemption is kept).

                Median time since last activity: **{open_prs['idle_days'].median() or 0:.0f} days**.
                """
            ),
        ]
    )
    return (open_prs,)


@app.cell
def _(alt, open_prs, pl, stale_days):
    _bins = [0, 7, 30, 90, 180, 365, 730, 1095, 1e9]
    _labels = ["<1 wk", "1 wk–1 mo", "1–3 mo", "3–6 mo", "6–12 mo", "1–2 yr", "2–3 yr", "3 yr+"]
    _d = open_prs.select(
        idle_bucket=pl.col("idle_days").cut(_bins[1:-1], labels=_labels).cast(pl.String),
        draft=pl.when(pl.col("is_draft")).then(pl.lit("draft")).otherwise(pl.lit("ready for review")),
    )
    alt.Chart(_d, title=f"Open PRs by time since last activity (stale line: {stale_days.value} d)").mark_bar().encode(
        x=alt.X("idle_bucket:N", sort=_labels, title="Time since last activity"),
        y=alt.Y("count():Q", title="Open PRs"),
        color=alt.Color("draft:N", title=None),
        tooltip=["idle_bucket:N", "draft:N", "count():Q"],
    ).properties(width="container", height=260)
    return


@app.cell
def _(mo, open_prs, pl):
    mo.vstack(
        [
            mo.md(
                "Oldest open PRs, most idle first."
            ),
            mo.ui.table(
                open_prs.sort("idle_days", descending=True).select(
                    "number",
                    "title",
                    "author",
                    "author_type",
                    "is_draft",
                    pl.col("age_days").round(0),
                    pl.col("idle_days").round(0),
                    pl.col("idle_updated_days").round(0),
                    pl.col("labels").list.join(", "),
                    pl.col("linked_issues").cast(pl.List(pl.String)).list.join(", "),
                    "url",
                ),
                page_size=10,
            ),
        ]
    )
    return


@app.cell
def _(close_at, mo, pl, prs_g, stale_days):
    merged = prs_g.filter(pl.col("outcome") == "merged")
    _s = stale_days.value
    _q = merged.select(
        [pl.col("max_gap_days").quantile(q).alias(f"p{int(q * 100)}") for q in (0.5, 0.75, 0.9, 0.95, 0.99)]
    ).row(0, named=True)
    _n = max(merged.height, 1)
    _flag = merged.filter(pl.col("max_gap_days") >= _s).height
    _kill = merged.filter(pl.col("max_gap_days") >= close_at).height if close_at is not None else 0
    _closed_txt = (
        f"if ≥ {close_at} days it would have been **closed**"
        if close_at is not None
        else "with auto-close off, nothing would have been closed"
    )
    _within = lambda d: (merged["max_gap_days"] < d).mean()
    mo.vstack(
        [
            mo.md(
                f"""
                ## 3. Merged PRs: how long did they sit idle?

                For each merged PR we take the **longest stretch with no commit, comment, review or
                force-push** between opening and merging. If that stretch was ≥ {_s} days the policy would
                have labelled it stale; {_closed_txt} (assuming nobody
                responded to the warning, and ignoring draft/WIP exemptions, which we can't reconstruct
                historically).
                """
            ),
            mo.hstack(
                [
                    mo.stat(f"{_q['p50']:.1f} d", label="Median longest idle stretch"),
                    mo.stat(f"{_q['p90']:.0f} d", label="90th percentile"),
                    mo.stat(f"{_flag}", label=f"Idle ≥ {_s} d (stale)", caption=f"{_flag / _n:.1%} of merged"),
                    *(
                        [mo.stat(f"{_kill}", label=f"Idle ≥ {close_at} d (closed)", caption=f"{_kill / _n:.1%} of merged")]
                        if close_at is not None
                        else []
                    ),
                ],
                justify="start",
            ),
            mo.md(
                f"""
                Share of merged PRs that never went idle for **1 week: {_within(7):.0%}**,
                **30 days: {_within(30):.0%}**, **90 days: {_within(90):.0%}**, **1 year: {_within(365):.0%}**.
                (75th / 95th / 99th percentile: {_q['p75']:.0f} / {_q['p95']:.0f} / {_q['p99']:.0f} days.)

                The PRs over the lines are the ones that would have needed someone to respond to the stale
                warning{" or reopen them" if close_at is not None else ""}. They are an upper bound: a warning
                comment itself would often have prompted activity.
                """
            ),
        ]
    )
    return (merged,)


@app.cell
def _(alt, close_at, days_x, merged, pl, policy_lines, stale_days):
    # Share of merged PRs whose longest idle stretch was at least x days, overall and by author type.
    def _surv(df, group):
        return (
            df.select(days=pl.col("max_gap_days"))
            .sort("days", descending=True)
            .with_columns(frac=pl.int_range(1, pl.len() + 1) / pl.len(), author_type=pl.lit(group))
        )

    _d = pl.concat(
        [_surv(merged, "all")]
        + [_surv(merged.filter(pl.col("author_type") == a), a) for a in sorted(merged["author_type"].unique())]
    )
    _line = alt.Chart(_d).mark_line(interpolate="step-after").encode(
        x=days_x("days:Q", "Longest idle stretch before merge", _d["days"].max()),
        y=alt.Y("frac:Q", axis=alt.Axis(format="%"), title="Share of merged PRs idle at least this long"),
        color=alt.Color("author_type:N", title="Author"),
        tooltip=["author_type:N", alt.Tooltip("days:Q", format=".1f"), alt.Tooltip("frac:Q", format=".1%")],
    )
    (_line + policy_lines(stale_days.value, close_at)).properties(
        title="How many merged PRs would a given idle threshold have hit?", width="container", height=300
    )
    return


@app.cell
def _(alt, merged, pl):
    _by_year = (
        merged.group_by("year")
        .agg(
            n=pl.len(),
            median=pl.col("max_gap_days").median(),
            p75=pl.col("max_gap_days").quantile(0.75),
            p90=pl.col("max_gap_days").quantile(0.9),
        )
        .sort("year")
        .unpivot(index=["year", "n"], variable_name="stat", value_name="days")
    )
    alt.Chart(_by_year, title="Longest idle stretch of merged PRs, by year opened").mark_line(point=True).encode(
        x=alt.X("year:O", title="Year opened"),
        y=alt.Y("days:Q", title="Longest idle stretch (days)"),
        color=alt.Color("stat:N", sort=["median", "p75", "p90"], title=None),
        tooltip=["year:O", "stat:N", alt.Tooltip("days:Q", format=".1f"), "n:Q"],
    ).properties(width="container", height=260)
    return


@app.cell
def _(close_at, merged, mo, pl, stale_days):
    # Share the policy would have acted on: closed if auto-close is on, otherwise marked stale.
    _s = close_at if close_at is not None else stale_days.value
    _what = "closed" if close_at is not None else "marked stale"

    def _summary(df, by):
        return (
            df.group_by(by)
            .agg(
                n=pl.len(),
                median_idle=pl.col("max_gap_days").median().round(1),
                p90_idle=pl.col("max_gap_days").quantile(0.9).round(0),
                **{f"share_{_what.split()[-1]}_ge_{_s}d": (pl.col("max_gap_days") >= _s).mean().round(3)},
            )
            .sort(by)
        )

    _sizes = merged.with_columns(
        size_bucket=pl.col("size").cut([10, 100, 500, 2000], labels=["≤10", "11–100", "101–500", "501–2000", ">2000"])
    )
    mo.vstack(
        [
            mo.md(f"Longest idle stretch (days) of merged PRs, and the share the policy would have {_what}:"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**By lines changed**"), mo.ui.table(_summary(_sizes, "size_bucket"), selection=None)]),
                    mo.vstack([mo.md("**By author type**"), mo.ui.table(_summary(merged, "author_type"), selection=None)]),
                ],
                widths="equal",
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Is there a threshold after which a PR is unlikely to be merged?

    Of PRs that at some point went *t* days with no activity, what share were eventually merged?

    PRs still open today are counted as "still open" (not yet resolved). The second line
    drops them and shows the merge rate among PRs that have been resolved either way.
    Only PRs at least *t* days old today are included at each *t*, so recent PRs don't bias long thresholds.
    """)
    return


@app.cell
def _(close_at, pl, prs_g, stale_days):
    # Evaluate every few days early on (where the curve moves fastest), coarser later,
    # and always at the chosen stale / close thresholds so their values are exact.
    THRESHOLDS = sorted(
        set(range(0, 61, 3))
        | set(range(60, 181, 15))
        | set(range(180, 1096, 45))
        | {stale_days.value}
        | ({close_at} if close_at is not None else set())
    )

    def conditional_outcomes(df, col):
        rows = []
        for t in THRESHOLDS:
            sub = df.filter((pl.col("age_days") >= t) & (pl.col(col) >= t))
            n = sub.height
            if n == 0:
                continue
            m = sub.filter(pl.col("outcome") == "merged").height
            c = sub.filter(pl.col("outcome") == "closed unmerged").height
            o = n - m - c
            rows.append(
                {
                    "t_days": t,
                    "n": n,
                    "merged": m,
                    "closed": c,
                    "still_open": o,
                    "p_merged": m / n,
                    "p_merged_resolved": m / (m + c) if (m + c) else None,
                }
            )
        return pl.DataFrame(rows)

    by_idle = conditional_outcomes(prs_g, "max_gap_days")
    return (by_idle,)


@app.cell
def _(alt, pl):
    def policy_lines(s, close_at=None):
        """Dashed vertical lines (with labels) at the stale threshold, and the close threshold if any."""
        layers = []
        # "stale" label sits left of its line and "closed" right of its, so they never overlap.
        lines = [(s, f"stale ({s} d)", "right", -5)]
        if close_at is not None:
            lines.append((close_at, f"closed ({close_at} d)", "left", 5))
        for d, label, align, dx in lines:
            base = alt.Chart(pl.DataFrame({"d": [d], "label": [label]}))
            layers.append(base.mark_rule(color="firebrick", strokeWidth=2.5, strokeDash=[7, 4]).encode(x="d:Q"))
            layers.append(
                base.mark_text(align=align, dx=dx, color="firebrick", fontSize=14, fontWeight="bold").encode(
                    x="d:Q", y=alt.value(12), text="label:N"
                )
            )
        return alt.layer(*layers)

    _TICKS = {0: "0", 1: "1 d", 2: "2 d", 7: "1 wk", 14: "2 wk", 30: "1 mo", 90: "3 mo", 180: "6 mo",
              365: "1 yr", 730: "2 yr", 1095: "3 yr"}
    _LABEL_EXPR = " : ".join(f"datum.value == {v} ? '{l}'" for v, l in _TICKS.items()) + " : ''"

    def days_x(field, title, max_days):
        """x encoding for a duration in days: ~linear below 1 day, logarithmic above (symlog),
        so short durations don't take up most of the width. Labelled in days/weeks/months/years."""
        return alt.X(
            field,
            scale=alt.Scale(type="symlog", domain=[0, max_days], nice=False),
            axis=alt.Axis(values=[v for v in _TICKS if v <= max_days], labelExpr=_LABEL_EXPR, grid=True),
            title=title,
        )

    return days_x, policy_lines


@app.cell
def _(alt, by_idle, close_at, days_x, mo, pl, policy_lines, stale_days):
    _s = stale_days.value

    def _chart(df, title, xlab):
        long = df.unpivot(
            index=["t_days", "n"], on=["p_merged", "p_merged_resolved"], variable_name="measure", value_name="p"
        ).with_columns(
            measure=pl.col("measure").replace(
                {"p_merged": "merged / all", "p_merged_resolved": "merged / resolved (excl. still open)"}
            )
        )
        x = days_x("t_days:Q", xlab, df["t_days"].max())
        lines = (
            alt.Chart(long)
            .mark_line(point=alt.OverlayMarkDef(size=18))
            .encode(
                x=x,
                y=alt.Y("p:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Eventually merged"),
                color=alt.Color("measure:N", title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["t_days:Q", "n:Q", alt.Tooltip("p:Q", format=".1%"), "measure:N"],
            )
        )
        return (lines + policy_lines(_s, close_at)).properties(title=title, width="container", height=280)

    def _at(df, t):
        r = df.filter(pl.col("t_days") == t).row(0, named=True)
        res = f"{r['p_merged_resolved']:.0%}" if r["p_merged_resolved"] is not None else "n/a"
        return f"**{r['p_merged']:.0%}** eventually merged ({res} of those resolved; n = {r['n']})"

    mo.vstack(
        [
            _chart(by_idle, "Merge rate given idle for ≥ t days at some point", "t = longest idle stretch"),
            mo.md(
                f"* PRs that went **{_s} days** without activity (would be marked stale): {_at(by_idle, _s)}.\n"
                + (
                    f"* PRs that went **{close_at} days** without activity (would be closed): {_at(by_idle, close_at)}."
                    if close_at is not None
                    else ""
                )
            ),
            mo.accordion({"Table": mo.ui.table(by_idle, selection=None)}),
        ]
    )
    return


@app.cell
def _(mo):
    hist_max = mo.ui.slider(start=30, stop=730, step=10, value=120, label="Show up to (days)", show_value=True)
    hist_bin = mo.ui.dropdown({"1 day": 1, "3 days": 3, "1 week": 7, "30 days": 30}, value="1 day", label="Bin width")
    hist_log = mo.ui.checkbox(value=True, label="Log-scale counts")
    mo.vstack(
        [
            mo.md("### How many merged PRs went through each length of idle stretch?"),
            mo.hstack([hist_bin, hist_max, hist_log], justify="start"),
        ]
    )
    return hist_bin, hist_log, hist_max


@app.cell
def _(
    alt,
    close_at,
    hist_bin,
    hist_log,
    hist_max,
    merged,
    mo,
    pl,
    policy_lines,
    stale_days,
):
    _s = stale_days.value
    _col, _w, _max = "max_gap_days", hist_bin.value, hist_max.value
    _name = "Longest idle stretch before merge"
    _counts = (
        merged.select(d=pl.col(_col))
        .filter(pl.col("d") < _max)
        .with_columns(start=(pl.col("d") // _w) * _w)
        .group_by("start")
        .len("merged")
        .with_columns(end=pl.col("start") + _w)
        .sort("start")
    )
    _beyond = merged.filter(pl.col(_col) >= _max).height
    _after_s = merged.filter(pl.col(_col) >= _s).height
    _y = alt.Y(
        "merged:Q",
        title="Merged PRs",
        scale=alt.Scale(type="symlog") if hist_log.value else alt.Scale(type="linear"),
        axis=alt.Axis(values=[0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) if hist_log.value else alt.Axis(),
    )
    _bars = (
        alt.Chart(_counts)
        .mark_bar(color="#4c78a8", opacity=0.85)
        .encode(
            x=alt.X("start:Q", title=f"{_name} (days)", scale=alt.Scale(domain=[0, _max])),
            x2="end:Q",
            y=_y,
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("start:Q", title="from day"),
                alt.Tooltip("end:Q", title="to day"),
                alt.Tooltip("merged:Q", title="merged PRs"),
            ],
        )
    )
    _n = max(merged.height, 1)
    mo.vstack(
        [
            (_bars + policy_lines(_s, close_at)).properties(
                title=f"Merged PRs by {_name.lower()}", width="container", height=280
            ),
            mo.md(
                f"{_after_s} merged PRs (**{_after_s / _n:.1%}**) had a {_name.lower()} of {_s} days or more"
                + (
                    f", and {(_k := merged.filter(pl.col(_col) >= close_at).height)} (**{_k / _n:.1%}**) "
                    f"of {close_at} days or more. "
                    if close_at is not None
                    else ". "
                )
                + 
                f"{_beyond} merged PRs are beyond the right edge of the chart (≥ {_max} days)."
            ),
        ]
    )
    return


@app.cell
def _(alt, mo, pl, prs_g):
    # For PRs that did get merged after a long idle stretch: how did they come back?
    _late = prs_g.filter((pl.col("outcome") == "merged") & (pl.col("max_gap_days") >= 90))
    # Open PRs are included, using their longest idle stretch so far (including the current one).
    _col = "max_gap_days"
    _what = "longest idle stretch"
    _outcomes = ["merged", "closed unmerged", "open"]
    _buckets = ["<1 wk", "1 wk–1 mo", "1–3 mo", "3–6 mo", "6–12 mo", "1 yr+"]
    _d = prs_g.select(
        "outcome",
        order=pl.col("outcome").replace_strict({o: i for i, o in enumerate(_outcomes)}),
        age_bucket=pl.col(_col).cut([7, 30, 90, 180, 365], labels=_buckets).cast(pl.String),
    )
    _chart = (
        alt.Chart(_d, title=f"All PRs: outcome by {_what}")
        .mark_bar()
        .encode(
            x=alt.X("age_bucket:N", sort=_buckets, title=f"{_what.capitalize()} (open PRs: so far)"),
            y=alt.Y("count():Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color(
                "outcome:N",
                title=None,
                scale=alt.Scale(domain=_outcomes, range=["#f58518", "#4c78a8", "#9d9d9d"]),
            ),
            order=alt.Order("order:Q"),
            tooltip=["age_bucket:N", "outcome:N", alt.Tooltip("count():Q", title="PRs")],
        )
        .properties(width="container", height=240)
    )
    _old = prs_g.filter(pl.col(_col) >= 365)
    _old_open = _old.filter(pl.col("outcome") == "open").height
    _old_merged = _old.filter(pl.col("outcome") == "merged").height
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Open PRs are shown by their {_what} so far. Of the {_old.height} PRs with a "
                f"{_what} of a year or more, **{_old_merged}** were merged and **{_old_open}** are still open."
            ),
            mo.md(
                f"**{_late.height}** PRs were merged after going ≥ 90 days without activity. "
                "These are shown below:"
            ),
            mo.ui.table(
                _late.sort("max_gap_days", descending=True).select(
                    "number",
                    "title",
                    "author",
                    "author_type",
                    "merged_by",
                    pl.col("max_gap_days").round(0),
                    pl.col("lifetime_days").round(0),
                    "n_commits",
                    "n_comments",
                    "n_force_pushes",
                    "url",
                ),
                page_size=10,
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
