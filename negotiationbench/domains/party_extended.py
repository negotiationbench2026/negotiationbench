"""
Party Extended domain: ANAC Party domain with latent issues.

Two parties negotiate event planning details. Latent issues introduce
entertainment and guest policy dimensions.
"""
from __future__ import annotations
from typing import List
from negotiationbench.core.latent_space import Issue

DOMAIN_NAME = "party_extended"
DOMAIN_DESCRIPTION = (
    "Two parties negotiate event planning: catering, venue, and music. "
    "Latent issues add photographer, guest policy, and decoration budget."
)

def create_realized_issues() -> List[Issue]:
    return [
        Issue("catering_budget", "continuous", [500.0, 5000.0]),
        Issue("venue_type", "discrete", ["indoor", "outdoor", "hybrid"]),
        Issue("music_type", "discrete", ["dj", "band", "playlist", "none"]),
    ]

def create_latent_issues() -> List[Issue]:
    return [
        Issue("photographer", "binary", [0, 1], expansion_cost=3.0),
        Issue("plus_ones_allowed", "discrete", [0, 1, 2, 5, 10], expansion_cost=2.0),
        Issue("decoration_budget", "continuous", [0.0, 1000.0], expansion_cost=4.0),
        Issue(
            issue_id="valet_parking",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=5.0,
        ),
        Issue(
            issue_id="live_streaming",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="custom_menu_items",
            issue_type="discrete",
            values=['standard', 'partial', 'full'],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="event_coordinator",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=8.0,
        ),
        Issue(
            issue_id="alcohol_license_extension",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=9.0,
        ),
        Issue(
            issue_id="floral_arrangement",
            issue_type="continuous",
            values=[0.0, 500.0],
            expansion_cost=4.0,
        ),
        Issue(
            issue_id="tent_rental",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=6.0,
        ),
        Issue(
            issue_id="shuttle_service",
            issue_type="binary",
            values=[0, 1],
            expansion_cost=7.0,
        ),
        Issue(
            issue_id="cleanup_crew",
            issue_type="discrete",
            values=['basic', 'standard', 'premium'],
            expansion_cost=5.0,
        ),
    ]

def sw_star_realized_estimate() -> float:
    return 100.0
