# /// script
# requires-python = ">=3.10"
# dependencies = ["polars>=1.0"]
# ///
"""Download every pull request of a GitHub repo, with activity timestamps.

Uses the `gh` CLI (must be logged in) to query the GraphQL API and writes:

  data/prs.parquet     one row per PR (state, dates, size, labels, ...)
  data/events.parquet  one row per activity event (commit, comment, review,
                       force-push)

The events table lets us measure *inactivity gaps* inside a PR, i.e. how long
a PR sat untouched before activity resumed. That is what a stale bot acts on.

Usage:
    uv run fetch_pr_data.py                     # MDAnalysis/mdanalysis
    uv run fetch_pr_data.py --repo owner/name
    uv run fetch_pr_data.py --fill-only         # only complete PRs with >100 items

PRs with more than 100 commits, comments, reviews or force-pushes are paged
in full in a second pass, so every PR's timeline is complete.

Force-pushes are fetched because a rebase or amend replaces the branch's
commits: the old ones (and their dates) vanish from the commit list, and the
force-push event is the only remaining record of when that work was pushed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 50, after: $cursor, orderBy: {field: CREATED_AT, direction: ASC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title url state isDraft
        createdAt updatedAt closedAt mergedAt
        additions deletions changedFiles
        authorAssociation
        author { login }
        mergedBy { login }
        labels(first: 20) { nodes { name } }
        closingIssuesReferences(first: 10) { nodes { number } }
        comments(last: 100) { totalCount nodes { createdAt author { login } } }
        reviews(last: 100) { totalCount nodes { submittedAt author { login } } }
        commits(last: 100) { totalCount nodes { commit { committedDate } } }
        forcePushes: timelineItems(last: 100, itemTypes: [HEAD_REF_FORCE_PUSHED_EVENT]) {
          filteredCount nodes { ... on HeadRefForcePushedEvent { createdAt actor { login } } }
        }
      }
    }
  }
}
"""


# Full history of one connection of one PR, for PRs with more than 100 items
# (the GraphQL page-size limit), so their timelines aren't cut off.
# Note: GitHub's API returns at most 250 commits per PR (both `commits` and
# the timeline), so PRs with more than 250 commits are still incomplete here.
CONNECTION_FIELDS = {
    "commit": ("commits", "commit { committedDate }", ""),
    "comment": ("comments", "createdAt author { login }", ""),
    "review": ("reviews", "submittedAt author { login }", ""),
    "force_push": (
        "timelineItems",
        "... on HeadRefForcePushedEvent { createdAt actor { login } }",
        "itemTypes: [HEAD_REF_FORCE_PUSHED_EVENT], ",
    ),
}
PAGE_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      %s(%sfirst: 100, after: $cursor) { pageInfo { hasNextPage endCursor } nodes { %s } }
    }
  }
}
"""


def gh_graphql(owner: str, name: str, cursor: str | None, query: str = QUERY, **extra) -> dict:
    cmd = [
        "gh", "api", "graphql",
        "-f", f"query={query}",
        "-F", f"owner={owner}",
        "-F", f"name={name}",
    ]
    if cursor:
        cmd += ["-F", f"cursor={cursor}"]
    for k, v in extra.items():
        cmd += ["-F", f"{k}={v}"]
    for attempt in range(5):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return json.loads(res.stdout)
        print(f"  retry {attempt + 1}: {res.stderr.strip()[:200]}", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(res.stderr)


def fetch(repo: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    owner, name = repo.split("/")
    prs, events = [], []
    cursor = None
    while True:
        page = gh_graphql(owner, name, cursor)["data"]["repository"]["pullRequests"]
        for n in page["nodes"]:
            login = (n["author"] or {}).get("login")
            prs.append({
                "number": n["number"],
                "title": n["title"],
                "url": n["url"],
                "state": n["state"],
                "is_draft": n["isDraft"],
                "created_at": n["createdAt"],
                "updated_at": n["updatedAt"],
                "closed_at": n["closedAt"],
                "merged_at": n["mergedAt"],
                "additions": n["additions"],
                "deletions": n["deletions"],
                "changed_files": n["changedFiles"],
                "author": login,
                "author_association": n["authorAssociation"],
                "merged_by": (n["mergedBy"] or {}).get("login"),
                "labels": [l["name"] for l in n["labels"]["nodes"]],
                "linked_issues": [i["number"] for i in n["closingIssuesReferences"]["nodes"]],
                "n_comments": n["comments"]["totalCount"],
                "n_reviews": n["reviews"]["totalCount"],
                "n_commits": n["commits"]["totalCount"],
                "n_force_pushes": n["forcePushes"]["filteredCount"],
            })
            num = n["number"]
            for c in n["comments"]["nodes"]:
                who = (c["author"] or {}).get("login")
                events.append((num, "comment", c["createdAt"], who == login))
            for r in n["reviews"]["nodes"]:
                if r["submittedAt"]:
                    events.append((num, "review", r["submittedAt"], False))
            for c in n["commits"]["nodes"]:
                events.append((num, "commit", c["commit"]["committedDate"], True))
            for fp in n["forcePushes"]["nodes"]:
                who = (fp["actor"] or {}).get("login")
                events.append((num, "force_push", fp["createdAt"], who == login))
        print(f"  {len(prs)} PRs fetched", file=sys.stderr)
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]

    ts = ["created_at", "updated_at", "closed_at", "merged_at"]
    prs_df = pl.DataFrame(prs).with_columns(
        [pl.col(c).str.to_datetime(time_zone="UTC") for c in ts]
    )
    ev_df = pl.DataFrame(
        events, schema=["number", "kind", "at", "by_author"], orient="row"
    ).with_columns(pl.col("at").str.to_datetime(time_zone="UTC"))
    return prs_df, ev_df


def fill_truncated(repo: str, prs: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Re-fetch every event of a kind for PRs where the main query hit 100."""
    owner, name = repo.split("/")
    totals = {
        "commit": "n_commits",
        "comment": "n_comments",
        "review": "n_reviews",
        "force_push": "n_force_pushes",
    }
    todo = [
        (row["number"], row["author"], kind)
        for row in prs.iter_rows(named=True)
        for kind, col in totals.items()
        if row[col] > 100
    ]
    if not todo:
        return events
    print(f"  paging full history for {len(todo)} truncated PR connections", file=sys.stderr)
    replaced, new_rows = [], []
    for number, pr_author, kind in todo:
        field, node_fields, args = CONNECTION_FIELDS[kind]
        query = PAGE_QUERY % (field, args, node_fields)
        cursor = None
        while True:
            conn = gh_graphql(owner, name, cursor, query, number=number)["data"][
                "repository"]["pullRequest"][field]
            for n in conn["nodes"]:
                if kind == "commit":
                    new_rows.append((number, kind, n["commit"]["committedDate"], True))
                elif kind == "comment":
                    who = (n["author"] or {}).get("login")
                    new_rows.append((number, kind, n["createdAt"], who == pr_author))
                elif kind == "force_push":
                    who = (n["actor"] or {}).get("login")
                    new_rows.append((number, kind, n["createdAt"], who == pr_author))
                elif n["submittedAt"]:
                    new_rows.append((number, kind, n["submittedAt"], False))
            if not conn["pageInfo"]["hasNextPage"]:
                break
            cursor = conn["pageInfo"]["endCursor"]
        replaced.append((number, kind))
    new = pl.DataFrame(
        new_rows, schema=["number", "kind", "at", "by_author"], orient="row"
    ).with_columns(pl.col("at").str.to_datetime(time_zone="UTC"))
    drop = pl.DataFrame(replaced, schema=["number", "kind"], orient="row")
    kept = events.join(drop, on=["number", "kind"], how="anti")
    return pl.concat([kept, new]).sort("number", "at")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="MDAnalysis/mdanalysis")
    p.add_argument("--out", default=str(Path(__file__).parent / "data"))
    p.add_argument(
        "--fill-only",
        action="store_true",
        help="don't re-download; only complete truncated PRs in existing data",
    )
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.fill_only:
        prs = pl.read_parquet(out / "prs.parquet")
        events = pl.read_parquet(out / "events.parquet")
    else:
        prs, events = fetch(args.repo)
        prs.write_parquet(out / "prs.parquet")
        (out / "FETCHED_AT").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    events = fill_truncated(args.repo, prs, events)
    events.write_parquet(out / "events.parquet")
    print(f"wrote {len(prs)} PRs, {len(events)} events to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
