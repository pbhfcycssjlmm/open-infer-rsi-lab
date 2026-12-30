#!/usr/bin/env python3
"""Automated frontier intel tracker with git mirroring and source pruning."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REG_PATH = ROOT / "intel_sources.json"
STATE_PATH = ROOT / "intel_state.json"
DIGEST_PATH = ROOT / "intel_digest_latest.md"
RETIRE_LOG = ROOT / "RETIREMENT_LOG.md"
def _resolve_gh_token() -> str | None:
    if env_tok := os.environ.get("GITHUB_TOKEN", "").strip():
        return env_tok
    candidates = [
        os.environ.get("INTEL_GH_TOKEN_FILE", "").strip(),
        str(Path.home() / ".config/infer-rsi-lab/gh_token"),
        str(Path.home() / ".config/open-infer-rsi-lab/gh_token"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return Path(cand).read_text(encoding="utf-8").strip()
    return None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc(ts: str | None) -> dt.datetime | None:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _proxy_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    if proxy_url:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    return urllib.request.build_opener()


def _http_get(url: str, proxy_url: str | None, gh_token: str | None = None) -> str:
    headers = {"User-Agent": "infer-rsi-lab-intel-sync/1.0", "Accept": "application/vnd.github+json"}
    if gh_token and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {gh_token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _proxy_opener(proxy_url).open(req, timeout=15) as resp:
            return resp.read().decode("utf-8", "ignore")
    except (urllib.error.URLError, OSError):
        if not proxy_url:
            raise
        with _proxy_opener(None).open(req, timeout=15) as resp:
            return resp.read().decode("utf-8", "ignore")


def _load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _match_kw(text: str, keywords: list[str]) -> list[str]:
    low = text.lower()
    matched: list[str] = []
    for k in keywords:
        kl = k.lower()
        if len(kl) <= 3:
            if re.search(rf"(?<![a-z0-9]){re.escape(kl)}(?![a-z0-9])", low):
                matched.append(k)
        elif kl in low:
            matched.append(k)
    return matched


def _has_valid_head(mirror: Path) -> bool:
    if not (mirror / ".git").exists():
        return False
    res = subprocess.run(
        ["git", "-C", str(mirror), "rev-parse", "--verify", "HEAD"],
        capture_output=True, text=True, timeout=15,
    )
    return res.returncode == 0


def _sync_git_repo(src: dict[str, Any], prev: dict[str, Any], proxy: str | None) -> tuple[list[str], dict[str, Any]]:
    mirror = ROOT / str(src.get("mirror_dir") or f"mirrors/{src['id']}")
    mirror.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ}
    if proxy:
        env.setdefault("https_proxy", proxy)
        env.setdefault("http_proxy", proxy)
    branch = str(src.get("branch", "main"))
    if not _has_valid_head(mirror):
        if mirror.exists():
            shutil.rmtree(mirror, ignore_errors=True)
        cmd = ["git", "-c", "http.version=HTTP/1.1", "clone", "--depth", "8", "-b", branch, src["url"], str(mirror)]
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True, timeout=120)
        old_sha = None
    else:
        old_sha = subprocess.check_output(["git", "-C", str(mirror), "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "-C", str(mirror), "-c", "http.version=HTTP/1.1", "fetch", "--depth", "8", "origin", branch],
                       env=env, check=True, capture_output=True, text=True, timeout=60)
        subprocess.run(["git", "-C", str(mirror), "reset", "--hard", f"origin/{branch}"],
                       check=True, capture_output=True, text=True, timeout=30)
    new_sha = subprocess.check_output(["git", "-C", str(mirror), "rev-parse", "--short", "HEAD"], text=True).strip()
    full_sha = subprocess.check_output(["git", "-C", str(mirror), "rev-parse", "HEAD"], text=True).strip()
    last_sha = prev.get("last_commit") or old_sha
    rng = f"{last_sha}..HEAD" if (last_sha and last_sha != full_sha) else "-n 5"
    fmt = "--pretty=format:%h %ad %s"
    args = ["git", "-C", str(mirror), "log", "--date=short", fmt] + (["-n", "5"] if rng == "-n 5" else [rng])
    commits = [l.strip() for l in subprocess.check_output(args, text=True).splitlines() if l.strip()]
    changed = last_sha != full_sha
    items = [f"`{c}`" for c in commits] if (changed or not last_sha) else []
    return items, {"last_commit": full_sha, "short_commit": new_sha, "recent_commits": commits[:5]}


def _sync_github(src: dict[str, Any], prev: dict[str, Any], proxy: str | None, tok: str | None) -> tuple[list[str], dict[str, Any]]:
    repo = src["repo"]
    kws = src.get("keywords", [])
    seen = set(prev.get("seen_keys", []))
    hits: list[str] = []
    if src["kind"] == "github_pr_watch":
        pulls = json.loads(_http_get(
            f"https://api.github.com/repos/{repo}/pulls?state=open&sort=updated&direction=desc&per_page=40", proxy, tok
        ))
        for p in pulls:
            title = str(p.get("title", ""))
            labels = " ".join(str(lb.get("name", "")) for lb in p.get("labels", []))
            matched = _match_kw(f"{title} {labels}", kws)
            if not matched:
                continue
            key = f"pr#{p['number']}@{p.get('updated_at','')[:10]}"
            seen.add(key)
            hits.append(f"[#{p['number']}]({p['html_url']}) ({','.join(matched[:3])}) — {title}")
    elif src["kind"] == "github_issue_watch":
        iq = str(src.get("issue_query", "")).strip()
        if iq:
            q = urllib.parse.quote(f"repo:{repo} is:issue is:open {iq}")
            issues = json.loads(_http_get(
                f"https://api.github.com/search/issues?q={q}&sort=updated&order=desc&per_page=20", proxy, tok
            )).get("items", [])
        else:
            issues = json.loads(_http_get(
                f"https://api.github.com/repos/{repo}/issues?state=open&sort=updated&direction=desc&per_page=30", proxy, tok
            ))
        prev_cursors = dict(prev.get("issue_cursors") or {})
        new_cursors = dict(prev_cursors)
        fetched_deltas = 0
        for p in issues:
            if "pull_request" in p:
                continue
            title = str(p.get("title", ""))
            labels = " ".join(str(lb.get("name", "")) for lb in p.get("labels", []))
            matched = _match_kw(f"{title} {labels}", kws)
            if not matched:
                continue
            num_s = str(p["number"])
            cur_c = int(p.get("comments", 0))
            cur_upd = str(p.get("updated_at", ""))
            old = prev_cursors.get(num_s)
            old_c = int(old.get("comments", 0)) if isinstance(old, dict) else 0
            old_upd = str(old.get("updated_at", "")) if isinstance(old, dict) else ""
            delta_c = max(0, cur_c - old_c) if isinstance(old, dict) else 0
            key = f"issue#{num_s}@{cur_upd[:10]}@c{cur_c}"
            is_new = (key not in seen) or (delta_c > 0) or (bool(old_upd) and cur_upd > old_upd)
            seen.add(key)
            new_cursors[num_s] = {"comments": cur_c, "updated_at": cur_upd}
            if is_new:
                tag = f" [+{delta_c} new comments]" if delta_c > 0 else (" [UPDATED]" if (old_upd and cur_upd > old_upd) else "")
                line = f"[#{num_s}]({p['html_url']}) ({','.join(matched[:3])}, c={cur_c}){tag} — {title}"
                if (delta_c > 0 or (old_upd and cur_upd > old_upd)) and fetched_deltas < 5:
                    fetched_deltas += 1
                    try:
                        since_q = f"&since={urllib.parse.quote(old_upd)}" if old_upd else ""
                        cmts = json.loads(_http_get(
                            f"https://api.github.com/repos/{repo}/issues/{num_s}/comments?per_page=5{since_q}", proxy, tok
                        ))
                        snippets = []
                        for c in cmts[-2:]:
                            who = (c.get("user") or {}).get("login", "unknown")
                            txt = re.sub(r"\s+", " ", str(c.get("body") or "")).strip()[:160]
                            if txt:
                                snippets.append(f"  - @{who}: {txt}")
                        if snippets:
                            line = line + "\n" + "\n".join(snippets)
                    except Exception:
                        pass
                hits.append(line)
        return hits[:12], {"seen_keys": sorted(seen)[-80:], "issue_cursors": new_cursors}
    else:
        rel = json.loads(_http_get(f"https://api.github.com/repos/{repo}/commits?per_page=8", proxy, tok))
        for c in rel:
            sha = str(c.get("sha", ""))[:7]
            msg = str(c.get("commit", {}).get("message", "")).splitlines()[0]
            key = f"commit@{sha}"
            if key not in seen:
                seen.add(key)
                hits.append(f"`{sha}` {msg}")
    return hits[:12], {"seen_keys": sorted(seen)[-80:]}


def _sync_arxiv(src: dict[str, Any], prev: dict[str, Any], proxy: str | None) -> tuple[list[str], dict[str, Any]]:
    url = src["url"]
    if src["kind"] == "arxiv_paper":
        aid = src["arxiv_id"]
        url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(aid)}"
    xml_txt = _http_get(url, proxy)
    entries = re.findall(r"<entry>(.*?)</entry>", xml_txt, re.S)
    seen = set(prev.get("seen_keys", []))
    hits: list[str] = []
    kws = src.get("keywords", [])
    for ent in entries[:10]:
        id_m = re.search(r"<id>(.*?)</id>", ent)
        t_m = re.search(r"<title>(.*?)</title>", ent, re.S)
        u_m = re.search(r"<updated>(.*?)</updated>", ent)
        eid = (id_m.group(1).strip() if id_m else "").split("/")[-1]
        title = re.sub(r"\s+", " ", t_m.group(1)).strip() if t_m else ""
        upd = (u_m.group(1).strip()[:10] if u_m else "")
        key = f"{eid}@{upd}"
        if src["kind"] == "arxiv_paper" or _match_kw(title + " " + ent, kws):
            is_new = key not in seen
            seen.add(key)
            if is_new or src["kind"] == "arxiv_paper":
                hits.append(f"`{eid}` ({upd}) {title}")
    return hits[:8], {"seen_keys": sorted(seen)[-60:]}
def _sync_url(src: dict[str, Any], prev: dict[str, Any], proxy: str | None) -> tuple[list[str], dict[str, Any]]:
    body = _http_get(src["url"], proxy)
    try:
        data = json.loads(body)
        if isinstance(data, list):
            seen = set(prev.get("seen_keys", []))
            hits = []
            for item in data[:10]:
                mid = str(item.get("id") or item.get("modelId") or "")
                mod = str(item.get("lastModified") or "")[:10]
                if mid and _match_kw(mid, src.get("keywords", [])):
                    key = f"{mid}@{mod}"
                    seen.add(key)
                    hits.append(f"`{mid}` ({mod})")
            return hits, {"seen_keys": sorted(seen)[-50:]}
        mod = data.get("lastModified") or data.get("sha") or ""
        tags = ",".join(data.get("tags", [])[:6])
        summary = f"lastModified={mod} tags=[{tags}]"
        changed = prev.get("summary") != summary
        return ([summary] if changed or not prev.get("summary") else []), {"summary": summary}
    except ValueError:
        summary = f"bytes={len(body)}"
        changed = prev.get("summary") != summary
        return ([summary] if changed or not prev.get("summary") else []), {"summary": summary}


def _resolve_pr_watch_ignore_repos(reg: dict[str, Any]) -> set[str]:
    pol = reg.get("policy") if isinstance(reg, dict) else {}
    raw_list = pol.get("pr_watch_ignore_repos", []) if isinstance(pol, dict) else []
    ignored = {str(r).strip().lower() for r in raw_list if str(r).strip()}
    env_raw = os.environ.get("INTEL_PR_WATCH_IGNORE_REPOS", "")
    for item in env_raw.split(","):
        if item.strip():
            ignored.add(item.strip().lower())
    return ignored


def _sync_my_prs(
    state: dict[str, Any],
    proxy: str | None,
    tok: str | None,
    *,
    ignore_repos: set[str] | None = None,
) -> tuple[list[str], int, int]:
    if not tok:
        return ["- (skipped: no GitHub token configured)"], 0, 0
    ignored = {r.strip().lower() for r in (ignore_repos or set()) if r and r.strip()}
    my_prs = state.setdefault("my_prs", {})
    if ignored:
        for stale_key in [k for k in my_prs if k.split("#", 1)[0].lower() in ignored]:
            my_prs.pop(stale_key, None)
    user = json.loads(_http_get("https://api.github.com/user", proxy, tok))
    login = str(user.get("login", "")).strip()
    if not login:
        return ["- (skipped: could not resolve authenticated login)"], 0, 0
    q = urllib.parse.quote(f"is:pr is:open author:{login}")
    lines: list[str] = []
    new_ext = 0
    raw_items: list[dict[str, Any]] = []
    seen_pr_keys: set[tuple[str, int]] = set()
    per_page = 100
    for page in range(1, 11):
        sr = json.loads(
            _http_get(
                f"https://api.github.com/search/issues?q={q}&per_page={per_page}&page={page}",
                proxy,
                tok,
            )
        )
        page_items = sr.get("items") or []
        if not page_items:
            break
        for it in page_items:
            dedup_key = (str(it.get("repository_url", "")), int(it.get("number", 0)))
            if dedup_key not in seen_pr_keys:
                seen_pr_keys.add(dedup_key)
                raw_items.append(it)
        total_count = int(sr.get("total_count") or 0)
        if len(page_items) < per_page or (total_count > 0 and len(raw_items) >= total_count):
            break
    items = [
        it for it in raw_items
        if (str(it.get("repository_url", "")).split("/repos/", 1)[-1] if "/repos/" in str(it.get("repository_url", "")) else "").lower() not in ignored
    ]

    def _inspect_pr(it: dict[str, Any]) -> tuple[str, dict[str, Any], list[str], int]:
        repo_url = str(it.get("repository_url", ""))
        repo = repo_url.split("/repos/", 1)[-1] if "/repos/" in repo_url else ""
        num = int(it["number"])
        pr_key = f"{repo}#{num}"
        prev_st = my_prs.get(pr_key) or {}
        if prev_st.get("updated_at") == it.get("updated_at") and prev_st.get("html_url"):
            head = f"[`{pr_key}`]({prev_st['html_url']}) (`draft={prev_st.get('draft')}` · `mergeable_state={prev_st.get('mergeable_state')}` · cached)"
            return pr_key, prev_st, [f"- {head}"], 0
        pr = json.loads(_http_get(f"https://api.github.com/repos/{repo}/pulls/{num}", proxy, tok))
        seen = set(prev_st.get("seen_events", []))
        evs: list[tuple[str, str, str, str]] = []
        for c in json.loads(_http_get(f"https://api.github.com/repos/{repo}/issues/{num}/comments?per_page=30", proxy, tok)):
            evs.append((f"ic:{c['id']}", (c.get("user") or {}).get("login", ""), c.get("body", ""), c.get("html_url", "")))
        for c in json.loads(_http_get(f"https://api.github.com/repos/{repo}/pulls/{num}/comments?per_page=30", proxy, tok)):
            evs.append((f"rc:{c['id']}", (c.get("user") or {}).get("login", ""), c.get("body", ""), c.get("html_url", "")))
        for r in json.loads(_http_get(f"https://api.github.com/repos/{repo}/pulls/{num}/reviews?per_page=30", proxy, tok)):
            if (r.get("state") == "COMMENTED" and not (r.get("body") or "").strip()):
                continue
            evs.append((f"rv:{r['id']}", (r.get("user") or {}).get("login", ""), f"[{r.get('state','')}] {r.get('body','')}", r.get("html_url", "")))
        unseen = []
        ext_delta = 0
        for eid, author, body, url in evs:
            if author and author != login and eid not in seen:
                snip = re.sub(r"\s+", " ", body).strip()[:120]
                unseen.append(f"`@{author}` {snip} ({url})")
                ext_delta += 1
            seen.add(eid)
        new_st = {
            "seen_events": sorted(seen)[-100:],
            "updated_at": it.get("updated_at") or pr.get("updated_at"),
            "mergeable_state": pr.get("mergeable_state"),
            "draft": pr.get("draft"),
            "html_url": pr.get("html_url"),
        }
        head = f"[`{pr_key}`]({pr.get('html_url')}) (`draft={pr.get('draft')}` · `mergeable_state={pr.get('mergeable_state')}` · ext_events={len(evs)})"
        out_lines = [f"- {head}"] + [f"  - **[ACTION REQUIRED]** {u}" for u in unseen]
        return pr_key, new_st, out_lines, ext_delta

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for pr_key, new_st, out_lines, ext_delta in pool.map(_inspect_pr, items):
            my_prs[pr_key] = new_st
            lines.extend(out_lines)
            new_ext += ext_delta
    return (lines or ["- (no open authored PRs)"]), len(items), new_ext


def cmd_sync(force: bool) -> int:
    reg = _load_json(REG_PATH, {"policy": {}, "sources": []})
    state = _load_json(STATE_PATH, {"runs": [], "sources": {}})
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or reg.get("policy", {}).get("proxy") or None
    tok = _resolve_gh_token()
    now_dt = dt.datetime.now(dt.timezone.utc)
    now_s = utc_now()
    digest_lines = [f"# Frontier Intel Digest ({now_s})", ""]
    errors: list[str] = []
    try:
        pr_lines, n_prs, n_new = _sync_my_prs(state, proxy, tok, ignore_repos=_resolve_pr_watch_ignore_repos(reg))
        digest_lines.append(f"## [UPSTREAM PR WATCH] Authored Open PRs (`open={n_prs}` · `new_external={n_new}`)")
        digest_lines.extend(pr_lines + [""])
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        errors.append(f"UPSTREAM_PR_WATCH: {err_msg}")
        digest_lines.extend(["## [UPSTREAM PR WATCH] (`ERROR`)", f"- `{err_msg}`", ""])

    for src in reg.get("sources", []):
        sid = src["id"]
        if src.get("status") == "retired":
            continue
        prev = state.setdefault("sources", {}).get(sid, {})
        last_dt = parse_utc(src.get("last_synced_utc"))
        interval = float(src.get("poll_interval_hours", 12)) * (2.0 if src.get("status") == "probation" else 1.0)
        if not force and last_dt and (now_dt - last_dt).total_seconds() < interval * 3600:
            cached_err = prev.get("error")
            cached_hits = prev.get("last_hits") or []
            if cached_err:
                digest_lines.append(f"## [{sid}] {src['name']} (`ERROR` · cached)")
                digest_lines.append(f"- `{cached_err}`")
            else:
                digest_lines.append(
                    f"## [{sid}] {src['name']} (`{src['tier']}` · `{src['status']}` · hits={len(cached_hits)} · cached)"
                )
                digest_lines.extend([f"- {h}" for h in cached_hits] if cached_hits else ["- (no new matching deltas)"])
            digest_lines.append("")
            continue
        try:
            kind = src["kind"]
            if kind == "git_repo":
                hits, new_st = _sync_git_repo(src, prev, proxy)
            elif kind in ("github_pr_watch", "github_repo_watch", "github_issue_watch"):
                hits, new_st = _sync_github(src, prev, proxy, tok)
            elif kind in ("arxiv_paper", "arxiv_feed"):
                hits, new_st = _sync_arxiv(src, prev, proxy)
            else:
                hits, new_st = _sync_url(src, prev, proxy)
            src["poll_count"] = int(src.get("poll_count", 0)) + 1
            src["last_synced_utc"] = now_s
            if hits:
                src["hit_count"] = int(src.get("hit_count", 0)) + len(hits)
                src["consecutive_empty_polls"] = 0
                src["last_useful_hit_utc"] = now_s
            else:
                src["consecutive_empty_polls"] = int(src.get("consecutive_empty_polls", 0)) + 1
            state["sources"][sid] = {**prev, **new_st, "last_hits": hits[:12], "error": None}
            digest_lines.append(f"## [{sid}] {src['name']} (`{src['tier']}` · `{src['status']}` · hits={len(hits)})")
            digest_lines.extend([f"- {h}" for h in hits] if hits else ["- (no new matching deltas)"])
            digest_lines.append("")
        except Exception as exc:  # keep polling remaining sources
            err_msg = f"{type(exc).__name__}: {exc}"
            errors.append(f"{sid}: {err_msg}")
            state["sources"][sid] = {**prev, "error": err_msg}
            digest_lines.append(f"## [{sid}] {src['name']} (`ERROR`)")
            digest_lines.append(f"- `{err_msg}`")
            digest_lines.append("")

    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    state["last_run_utc"] = now_s
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    DIGEST_PATH.write_text("\n".join(digest_lines).rstrip() + "\n", encoding="utf-8")
    print(f"INTEL_SYNC_DONE sources={len(reg.get('sources', []))} errors={len(errors)} digest={DIGEST_PATH.name}")
    return 0


def cmd_prune() -> int:
    reg = _load_json(REG_PATH, {"policy": {}, "sources": []})
    pol = reg.get("policy", {})
    prob_th = int(pol.get("probation_empty_polls", 6))
    retire_th = int(pol.get("retire_empty_polls", 12))
    protected = set(pol.get("protected_sources", {}))
    now_dt = dt.datetime.now(dt.timezone.utc)
    changed: list[str] = []
    for src in reg.get("sources", []):
        sid, st = src["id"], src.get("status", "active")
        empty = int(src.get("consecutive_empty_polls", 0))
        polls = int(src.get("poll_count", 0))
        last_use = parse_utc(src.get("last_useful_hit_utc"))
        stale_days = (now_dt - last_use).total_seconds() / 86400.0 if last_use else 0.0
        if src.get("superseded_by") and st != "retired":
            src["status"] = "retired"
            changed.append(f"- {utc_now()} | `{sid}` (`{src['name']}`): active -> retired (superseded_by={src['superseded_by']})")
        elif st == "active" and (empty >= prob_th or (polls >= prob_th and last_use and stale_days > float(src.get("ttl_days", 30)))):
            src["status"] = "probation"
            changed.append(f"- {utc_now()} | `{sid}` (`{src['name']}`): active -> probation (empty={empty}, stale_days={stale_days:.1f})")
        elif st == "probation" and empty >= retire_th:
            if sid in protected:
                # Referenced sources never auto-retire; capping at probation keeps them
                # visible in the digest while a human decides whether to drop them.
                if empty != retire_th:
                    src["consecutive_empty_polls"] = retire_th
                continue
            src["status"] = "retired"
            changed.append(f"- {utc_now()} | `{sid}` (`{src['name']}`): probation -> retired (empty={empty})")
    if changed:
        prev_log = RETIRE_LOG.read_text(encoding="utf-8") if RETIRE_LOG.exists() else "# Intel Source Lifecycle & Retirement Log\n\n"
        RETIRE_LOG.write_text(prev_log + "\n".join(changed) + "\n", encoding="utf-8")
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"INTEL_PRUNE_DONE transitions={len(changed)}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    reg = _load_json(REG_PATH, {"policy": {}, "sources": []})
    assert all(s["id"] != args.id for s in reg["sources"]), f"Duplicate id {args.id}"
    ttl = 45 if args.tier == "S" else (30 if args.tier == "A" else 21)
    hrs = 6 if args.tier == "S" else (12 if args.tier == "A" else 24)
    entry: dict[str, Any] = {
        "id": args.id, "name": args.name, "tier": args.tier, "kind": args.kind, "url": args.url,
        "keywords": [k.strip() for k in args.keywords.split(",") if k.strip()],
        "status": "active", "ttl_days": ttl, "poll_interval_hours": hrs,
        "consecutive_empty_polls": 0, "poll_count": 0, "hit_count": 0, "useful_hit_count": 0,
        "last_synced_utc": None, "last_useful_hit_utc": None, "superseded_by": None,
    }
    if args.kind in ("github_pr_watch", "github_repo_watch"):
        entry["repo"] = args.url.rstrip("/").replace("https://github.com/", "")
    elif args.kind == "git_repo":
        entry["branch"] = args.branch
        entry["mirror_dir"] = f"mirrors/{args.id}"
    reg["sources"].append(entry)
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"INTEL_ADDED id={args.id} kind={args.kind}")
    return 0


def cmd_mark_useful(args: argparse.Namespace) -> int:
    reg = _load_json(REG_PATH, {"policy": {}, "sources": []})
    for src in reg["sources"]:
        if src["id"] == args.id:
            src["useful_hit_count"] = int(src.get("useful_hit_count", 0)) + 1
            src["consecutive_empty_polls"] = 0
            src["last_useful_hit_utc"] = utc_now()
            src["status"] = "active"
            REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"INTEL_MARKED_USEFUL id={args.id} count={src['useful_hit_count']}")
            return 0
    raise SystemExit(f"Source id not found: {args.id}")


def cmd_watch_prs() -> int:
    reg = _load_json(REG_PATH, {"policy": {}, "sources": []})
    state = _load_json(STATE_PATH, {"runs": [], "sources": {}})
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or reg.get("policy", {}).get("proxy") or None
    tok = _resolve_gh_token()
    pr_lines, n_prs, n_new = _sync_my_prs(state, proxy, tok, ignore_repos=_resolve_pr_watch_ignore_repos(reg))
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for ln in pr_lines:
        print(ln)
    print(f"PR_WATCH_DONE open_prs={n_prs} new_external={n_new}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Frontier intel updater & lifecycle pruner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_sync = sub.add_parser("sync"); p_sync.add_argument("--force", action="store_true")
    sub.add_parser("prune")
    sub.add_parser("watch-prs")
    p_add = sub.add_parser("add")
    for k in ("--id", "--name", "--kind", "--url"):
        p_add.add_argument(k, required=True)
    p_add.add_argument("--tier", default="A", choices=["S", "A", "B"])
    p_add.add_argument("--keywords", default="ascend,vllm,inference")
    p_add.add_argument("--branch", default="main")
    p_mark = sub.add_parser("mark-useful"); p_mark.add_argument("id")
    args = ap.parse_args()
    if args.cmd == "sync":
        return cmd_sync(args.force)
    if args.cmd == "prune":
        return cmd_prune()
    if args.cmd == "watch-prs":
        return cmd_watch_prs()
    if args.cmd == "add":
        return cmd_add(args)
    return cmd_mark_useful(args)


if __name__ == "__main__":
    raise SystemExit(main())
