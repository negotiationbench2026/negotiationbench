"""
Contract Service domain: B2B software service contract negotiation.

A vendor and a client negotiate a software service contract.
Latent issues introduce customisation and white-labelling options.
"""
from __future__ import annotations
from typing import List
from negotiationbench.core.latent_space import Issue

DOMAIN_NAME = "contract_service"
DOMAIN_DESCRIPTION = (
    "A software vendor and a client negotiate a service contract: "
    "price, SLA, and support level. Latent issues add custom development, "
    "white-labelling, and training sessions."
)

def create_realized_issues() -> List[Issue]:
    return [
        Issue("monthly_fee", "continuous", [500.0, 10000.0]),
        Issue("sla_uptime_pct", "discrete", [99.0, 99.5, 99.9, 99.99]),
        Issue("support_tier", "discrete", ["email", "phone", "dedicated"]),
    ]

def create_latent_issues() -> List[Issue]:
    return [
        Issue("custom_development_hours", "continuous", [0.0, 200.0], expansion_cost=10.0),
        Issue("white_label_rights", "binary", [0, 1], expansion_cost=12.0),
        Issue("training_sessions", "discrete", [0, 1, 2, 5, 10], expansion_cost=6.0),
        Issue(
            issue_id="source_code_escrow",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="performance_bonus",
            issue_type="continuous",
            values=[0.0, 0.2],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="audit_rights",
            issue_type="discrete",
            values=['none', 'annual', 'on_demand'],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="data_portability",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="price_lock_years",
            issue_type="discrete",
            values=['none', '1yr', '3yr'],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="referral_discount",
            issue_type="continuous",
            values=[0.0, 0.15],
            expansion_cost=4.0,
        ),
        Issue(
            issue_id="ip_ownership_clause",
            issue_type="discrete",
            values=['vendor', 'client', 'joint'],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="liability_cap_multiplier",
            issue_type="continuous",
            values=[1.0, 5.0],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="renewal_discount",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
    ]

def sw_star_realized_estimate() -> float:
    return 200.0
