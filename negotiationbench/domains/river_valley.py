"""
River Valley domain: bilateral water rights negotiation.

Two municipalities negotiate water allocation from a shared river.
Realized issues cover the core water rights; latent issues introduce
ecological and economic dimensions that create creative surplus.

Domain used in: HHAI 2026 paper (motivation example).

Realized issues (D_R):
  water_allocation   : fraction of river flow allocated to Agent A [0.0, 1.0]
  flow_rate_minimum  : guaranteed minimum flow during drought [0, 100] m³/s
  maintenance_cost   : cost sharing ratio [0.0, 1.0]

Latent issues (D_L):
  fish_passage_fund     : binary — joint ecological fund (yes/no)
  tourism_revenue_share : continuous — % of tourism revenue shared [0.0, 0.3]
  drought_protocol      : discrete — water restriction protocol
"""

from __future__ import annotations

from typing import List

from negotiationbench.core.latent_space import Issue


DOMAIN_NAME = "river_valley"

DOMAIN_DESCRIPTION = (
    "Two municipalities negotiate water rights and allocation from a shared river. "
    "Core issues cover flow allocation, minimum guaranteed flow, and maintenance costs. "
    "Creative surplus can be unlocked by adding ecological and economic dimensions."
)


def create_realized_issues() -> List[Issue]:
    """Return the initial realized issue set D_R."""
    return [
        Issue(
            issue_id="water_allocation",
            issue_type="continuous",
            values=[0.0, 1.0],
        ),
        Issue(
            issue_id="flow_rate_minimum",
            issue_type="continuous",
            values=[0.0, 100.0],
        ),
        Issue(
            issue_id="maintenance_cost_share",
            issue_type="continuous",
            values=[0.0, 1.0],
        ),
    ]


def create_latent_issues() -> List[Issue]:
    """Return the latent issue set D_L with expansion costs."""
    return [
        Issue(
            issue_id="fish_passage_fund",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="tourism_revenue_share",
            issue_type="continuous",
            values=[0.0, 0.3],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="drought_protocol",
            issue_type="discrete",
            values=["none", "voluntary", "mandatory"],
            expansion_cost=4.0,
        ),
        Issue(
            issue_id="flood_insurance_pool",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="sediment_management_fund",
            issue_type="continuous",
            values=[0.0, 0.2],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="water_quality_monitoring",
            issue_type="discrete",
            values=['none', 'quarterly', 'monthly'],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="riparian_restoration",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="groundwater_access_rights",
            issue_type="continuous",
            values=[0.0, 0.5],
            expansion_cost=9.0,
        ),
        Issue(
            issue_id="emergency_water_reserve",
            issue_type="discrete",
            values=['none', 'small', 'large'],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="hydropower_revenue_split",
            issue_type="continuous",
            values=[0.0, 0.3],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="wetland_preservation",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="irrigation_priority",
            issue_type="discrete",
            values=['equal', 'senior', 'junior'],
            expansion_cost=6.0,
        ),
    ]


def sw_star_realized_estimate() -> float:
    """Estimated SW*(D_R) from local search over realized issues."""
    return 150.0
