"""
Constraint dictionary parser for nonlinear utility spaces.

Parses XML-based constraint files that define each agent's utility space,
including issues, value ranges (regions), and constraints.

Translated and refactored from the original src.zip engine.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class IssueConstraint:
    """A single issue constraint: issue index and its allowed value range."""
    issue_id: int
    min_value: float
    max_value: float


@dataclass
class ConstraintGroup:
    """A group of issue constraints that together form one utility constraint."""
    issues: List[IssueConstraint] = field(default_factory=list)


@dataclass
class AgentConstraintInfo:
    """All constraint groups for a single agent."""
    agent_id: int
    constraint_groups: List[ConstraintGroup] = field(default_factory=list)


class ConstraintDict:
    """
    Parses a constraint XML file and builds a dictionary representation
    of each agent's utility space.

    XML structure expected:
        <constraints>
          <agent>                          <!-- one per agent -->
            <constraint>                   <!-- one per constraint group -->
              <issue min="..." max="...">ISSUE_ID</issue>
              ...
            </constraint>
            ...
          </agent>
          ...
        </constraints>
    """

    def __init__(self, num_agents: int, constraint_file: Path) -> None:
        """
        Args:
            num_agents: Number of negotiating agents.
            constraint_file: Path to the XML constraint file.
        """
        self.num_agents = num_agents
        self._tree = ET.parse(constraint_file)
        self._root = self._tree.getroot()
        self._constraint_dict: Optional[Dict[int, AgentConstraintInfo]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> Dict[int, AgentConstraintInfo]:
        """Parse the XML and return the full constraint dictionary.

        Returns:
            Mapping from agent_id (0-indexed) to AgentConstraintInfo.
        """
        if self._constraint_dict is not None:
            return self._constraint_dict

        result: Dict[int, AgentConstraintInfo] = {}
        for agent_idx in range(self.num_agents):
            agent_info = self._parse_agent(agent_idx)
            result[agent_idx] = agent_info

        self._constraint_dict = result
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_agent(self, agent_idx: int) -> AgentConstraintInfo:
        """Parse all constraint groups for a single agent."""
        agent_elem = self._root[agent_idx]
        num_constraints = len(agent_elem)
        agent_info = AgentConstraintInfo(agent_id=agent_idx)

        for constraint_idx in range(num_constraints):
            group = self._parse_constraint_group(agent_elem, constraint_idx)
            agent_info.constraint_groups.append(group)

        return agent_info

    def _parse_constraint_group(
        self,
        agent_elem: ET.Element,
        constraint_idx: int,
    ) -> ConstraintGroup:
        """Parse a single constraint group (a <constraint> element)."""
        constraint_elem = agent_elem[constraint_idx]
        num_issues = len(constraint_elem)
        group = ConstraintGroup()

        for issue_idx in range(num_issues):
            issue = self._parse_issue(constraint_elem, issue_idx)
            group.issues.append(issue)

        return group

    @staticmethod
    def _parse_issue(constraint_elem: ET.Element, issue_idx: int) -> IssueConstraint:
        """Parse a single <issue> element."""
        issue_elem = constraint_elem[issue_idx]
        attrs = issue_elem.attrib
        return IssueConstraint(
            issue_id=int(issue_elem.text or 0),
            min_value=float(attrs["min"]),
            max_value=float(attrs["max"]),
        )


# ------------------------------------------------------------------
# Convenience function (mirrors original constraintDict() call pattern)
# ------------------------------------------------------------------

def load_constraint_dict(
    num_agents: int,
    constraint_file: Path,
) -> Dict[int, AgentConstraintInfo]:
    """Load and parse a constraint XML file into a constraint dictionary.

    Args:
        num_agents: Number of negotiating agents.
        constraint_file: Path to the XML constraint file.

    Returns:
        Mapping from agent_id to AgentConstraintInfo.
    """
    parser = ConstraintDict(num_agents, constraint_file)
    return parser.build()
