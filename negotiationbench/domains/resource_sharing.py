"""
Resource Sharing domain: computational resource sharing negotiation.

Two research groups negotiate shared HPC cluster usage.
Latent issues introduce data sharing and publication rights.
"""
from __future__ import annotations
from typing import List
from negotiationbench.core.latent_space import Issue

DOMAIN_NAME = "resource_sharing"
DOMAIN_DESCRIPTION = (
    "Two research groups negotiate HPC cluster time allocation, priority access, "
    "and cost sharing. Latent issues add data sharing and co-authorship rights."
)

def create_realized_issues() -> List[Issue]:
    return [
        Issue("gpu_hours_weekly", "continuous", [0.0, 500.0]),
        Issue("priority_access_slots", "discrete", [0, 1, 2, 3, 5]),
        Issue("cost_share_ratio", "continuous", [0.0, 1.0]),
    ]

def create_latent_issues() -> List[Issue]:
    return [
        Issue("data_sharing_agreement", "binary", [0, 1], expansion_cost=6.0),
        Issue("publication_rights",
              "discrete", ["none", "acknowledgement", "co-author"], expansion_cost=8.0),
        Issue("preemption_rights", "binary", [0, 1], expansion_cost=5.0),
        Issue(
            issue_id="storage_quota",
            issue_type="continuous",
            values=[0.0, 100.0],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="network_bandwidth",
            issue_type="discrete",
            values=['shared', 'guaranteed', 'dedicated'],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="carbon_credit_sharing",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="maintenance_window_priority",
            issue_type="discrete",
            values=['random', 'rotating', 'fixed'],
            expansion_cost=4.0,
        ),
        Issue(
            issue_id="disaster_recovery_support",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="software_license_pooling",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="backup_power_share",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="cooling_cost_split",
            issue_type="continuous",
            values=[0.0, 0.5],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="hardware_refresh_cycle",
            issue_type="discrete",
            values=['3yr', '4yr', '5yr'],
            expansion_cost=5.0,
        ),
    ]

def sw_star_realized_estimate() -> float:
    return 160.0
