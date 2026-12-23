# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Internal repository maintainer & contributor governance toolkit (``devtools``).

Kept strictly outside the customer-facing ``infer_rsi`` SDK package so customer
deployments carry zero maintainer-only PR routing, docs-sync, or anti-rot code.
"""

from devtools.console_audit import audit_console_anti_rot
from devtools.docs_sync import (
    apply_rendered_catalog,
    check_docs_pipeline,
    check_philosophy_and_references,
    load_catalog,
    render_error_catalog_md,
    resolve_repo_root,
    run_docs_sync_cli,
    scan_code_error_codes,
)
from devtools.pr_routing import (
    balanced_green_mcmf,
    build_committer_routing_plan,
    exact_min_set_cover,
    match_codeowners,
    min_max_load_dinic,
    parse_codeowners,
    render_committer_routing_markdown,
)
from devtools.pr_routing_html import (
    load_private_directory,
    render_committer_routing_assets,
    render_committer_routing_html,
    strip_markdown_for_im,
)
from devtools.quality_guard import (
    audit_layer_inversion_and_code_hygiene,
    audit_patch_lifecycle,
    audit_repo_anti_rot,
    audit_unit_tests_anti_tautology,
    audit_upstream_architecture_half_life,
    audit_upstream_pr_preflight,
)
from devtools.upstream_pr_registry import (
    FLAGSHIP_UPSTREAM_ENTRIES,
    UpstreamPREntry,
    UpstreamPRState,
    summarize_upstream_portfolio,
)

__all__ = [
    "FLAGSHIP_UPSTREAM_ENTRIES",
    "UpstreamPREntry",
    "UpstreamPRState",
    "apply_rendered_catalog",
    "audit_console_anti_rot",
    "audit_layer_inversion_and_code_hygiene",
    "audit_patch_lifecycle",
    "audit_repo_anti_rot",
    "audit_unit_tests_anti_tautology",
    "audit_upstream_architecture_half_life",
    "audit_upstream_pr_preflight",
    "balanced_green_mcmf",
    "build_committer_routing_plan",
    "check_docs_pipeline",
    "check_philosophy_and_references",
    "exact_min_set_cover",
    "load_catalog",
    "load_private_directory",
    "match_codeowners",
    "min_max_load_dinic",
    "parse_codeowners",
    "render_committer_routing_assets",
    "render_committer_routing_html",
    "render_committer_routing_markdown",
    "render_error_catalog_md",
    "resolve_repo_root",
    "run_docs_sync_cli",
    "scan_code_error_codes",
    "strip_markdown_for_im",
    "summarize_upstream_portfolio",
]
