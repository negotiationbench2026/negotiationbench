"""
Startup Acquisition domain: bilateral M&A negotiation.

An acquirer and a founder negotiate the terms of a startup acquisition.
Core issues cover price and equity; latent issues introduce post-acquisition
arrangements that can create significant joint value.

Realized issues (D_R):
  acquisition_price  : total purchase price [1M, 50M] USD
  equity_retention   : founder retains equity % [0.0, 0.3]
  vesting_period     : founder vesting cliff in months [12, 48]

Latent issues (D_L):
  ip_license_back    : binary — founder retains IP license for side projects
  earnout_percentage : continuous — revenue-based earnout % [0.0, 0.2]
  advisory_seat      : discrete — board/advisory seat type
"""

from __future__ import annotations
from typing import List
from negotiationbench.core.latent_space import Issue

DOMAIN_NAME = "startup_acquisition"

DOMAIN_DESCRIPTION = (
    "An acquirer and a startup founder negotiate M&A terms. "
    "Core issues cover acquisition price, equity retention, and vesting. "
    "Latent issues add post-acquisition arrangements that align incentives."
)


def create_realized_issues() -> List[Issue]:
    return [
        Issue("acquisition_price", "continuous", [1_000_000.0, 50_000_000.0]),
        Issue("equity_retention", "continuous", [0.0, 0.3]),
        Issue("vesting_period_months", "discrete", [12, 24, 36, 48]),
    ]


def create_latent_issues() -> List[Issue]:
    return [
        Issue("ip_license_back", "binary", [0, 1], expansion_cost=6.0),
        Issue("earnout_percentage", "continuous", [0.0, 0.2], expansion_cost=9.0),
        Issue("advisory_seat", "discrete",
              ["none", "observer", "advisory", "board"], expansion_cost=7.0),
        Issue(
            issue_id="non_compete_duration",
            issue_type="discrete",
            values=['none', '1yr', '2yr'],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="key_employee_retention",
            issue_type="continuous",
            values=[0.0, 0.5],
            expansion_cost=9.0,
        ),
        Issue(
            issue_id="technology_licensing_back",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="customer_list_access",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="brand_name_retention",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="transition_support_months",
            issue_type="discrete",
            values=['none', '3mo', '6mo'],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="data_room_access",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="retention_bonus_pool",
            issue_type="continuous",
            values=[0.0, 0.15],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="office_lease_transfer",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
    ]


def sw_star_realized_estimate() -> float:
    return 180.0
