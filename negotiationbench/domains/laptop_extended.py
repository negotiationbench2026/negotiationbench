"""
Laptop Extended domain: ANAC Laptop domain with latent issues.

Buyer and seller negotiate laptop purchase with warranty extensions
and software bundles as creative latent dimensions.
"""
from __future__ import annotations
from typing import List
from negotiationbench.core.latent_space import Issue

DOMAIN_NAME = "laptop_extended"
DOMAIN_DESCRIPTION = (
    "Buyer and seller negotiate laptop purchase price, delivery, and warranty. "
    "Latent issues add software bundles and trade-in arrangements."
)

def create_realized_issues() -> List[Issue]:
    return [
        Issue("price", "discrete", [1000, 1200, 1400, 1600, 1800, 2000]),
        Issue("delivery_days", "discrete", [1, 3, 5, 7, 14]),
        Issue("warranty_years", "discrete", [1, 2, 3]),
    ]

def create_latent_issues() -> List[Issue]:
    return [
        Issue("extended_warranty", "binary", [0, 1], expansion_cost=3.0),
        Issue("software_bundle", "discrete",
              ["none", "basic", "professional", "enterprise"], expansion_cost=5.0),
        Issue("trade_in_credit", "continuous", [0.0, 300.0], expansion_cost=4.0),
        Issue(
            issue_id="priority_support_tier",
            issue_type="discrete",
            values=['standard', 'priority', 'platinum'],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="battery_replacement",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=4.0,
        ),
        Issue(
            issue_id="accessories_bundle",
            issue_type="continuous",
            values=[0.0, 200.0],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="data_migration_service",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="recycling_credit",
            issue_type="continuous",
            values=[0.0, 100.0],
            expansion_cost=3.0,
        ),
        Issue(
            issue_id="loaner_device",
            issue_type="discrete",
            values=['none', 'basic', 'equivalent'],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="insurance_coverage",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="upgrade_path_discount",
            issue_type="continuous",
            values=[0.0, 0.2],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="cloud_storage_bundle",
            issue_type="discrete",
            values=['none', '100gb', '1tb'],
            expansion_cost=4.0,
        ),
    ]

def sw_star_realized_estimate() -> float:
    return 120.0
