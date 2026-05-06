"""
NegotiationBench domain registry.
"""
from negotiationbench.domains import (
    river_valley, laptop_extended, party_extended,
    startup_acquisition, resource_sharing, contract_service,
)

DOMAINS = {
    "river_valley":        river_valley,
    "laptop_extended":     laptop_extended,
    "party_extended":      party_extended,
    "startup_acquisition": startup_acquisition,
    "resource_sharing":    resource_sharing,
    "contract_service":    contract_service,
}

def get_domain(name: str):
    if name not in DOMAINS:
        raise ValueError(f"Unknown domain '{name}'. Available: {list(DOMAINS)}")
    return DOMAINS[name]
