import json
import random
import sys
from typing import List, Dict, Any


class Constraint:
    def __init__(self, constraint_id: int, cardinality: int, dimension: int, 
                 value_num: int, max_width: int, gradient: int):
        self.constraint_id = constraint_id
        self.dimension = dimension
        self.value_num = value_num
        self.max_width = max_width
        self.gradient = gradient
        self.cardinality = cardinality
        self.min_values = [0] * dimension
        self.max_values = [0] * dimension
        self.center = [float('-inf')] * dimension
        self.utility = 0
    
    def create_constraints_random(self):
        # Initialize center points
        for i in range(self.dimension):
            self.center[i] = float('-inf')
        
        # Randomly select dimensions for this constraint
        selected_dimensions = 0
        while selected_dimensions < self.cardinality:
            dim = random.randint(0, self.dimension - 1)
            if self.center[dim] == float('-inf'):
                self.center[dim] = random.randint(0, self.value_num - 1)
                selected_dimensions += 1
        
        self.utility = random.randint(self.gradient, self.gradient * self.cardinality + self.gradient)
        
        # Set min and max values
        for i in range(self.dimension):
            if self.center[i] == float('-inf'):
                self.min_values[i] = self.max_values[i] = random.randint(0, self.value_num - 1)
            else:
                width = random.randint(1, self.max_width)
                self.max_values[i] = min(self.center[i] + width, self.value_num - 1)
                self.min_values[i] = max(self.center[i] - width, 0)
    
    def create_constraints_centered(self, point: List[int]):
        basic_point = point.copy()
        
        # Remove dimensions to match cardinality
        dimensions_to_remove = len(basic_point) - self.cardinality
        for _ in range(dimensions_to_remove):
            while True:
                dim = random.randint(0, self.dimension - 1)
                if basic_point[dim] != float('-inf'):
                    basic_point[dim] = float('-inf')
                    break
        
        self.center = basic_point.copy()
        self.utility = random.randint(self.gradient, self.gradient * self.cardinality + self.gradient)
        
        # Set min and max values
        for i in range(self.dimension):
            if basic_point[i] == float('-inf'):
                self.min_values[i] = self.max_values[i] = random.randint(0, self.value_num - 1)
            else:
                width = random.randint(1, self.max_width)
                self.max_values[i] = min(basic_point[i] + width, self.value_num - 1)
                self.min_values[i] = max(basic_point[i] - width, 0)


class Agent:
    def __init__(self, agent_id: int, constraints_info: List[int], value_num: int, 
                 max_width: int, gradient: int, max_reservation_value: int):
        self.agent_id = agent_id
        self.constraints_info = constraints_info
        self.dimension = len(constraints_info)
        self.value_num = value_num
        self.max_width = max_width
        self.gradient = gradient
        self.reservation = random.randint(0, max_reservation_value)
        
        self.total_num = sum(constraints_info)
        self.constraints = []
    
    def create_constraints_random(self):
        constraint_num = 0
        for d in range(self.dimension):
            for i in range(self.constraints_info[d]):
                constraint = Constraint(constraint_num, d + 1, self.dimension, 
                                      self.value_num, self.max_width, self.gradient)
                constraint.create_constraints_random()
                self.constraints.append(constraint)
                constraint_num += 1
    
    def create_constraints_centered(self, center_point: List[int]):
        constraint_num = 0
        for d in range(self.dimension):
            for i in range(self.constraints_info[d]):
                constraint = Constraint(constraint_num, d + 1, self.dimension, 
                                      self.value_num, self.max_width, self.gradient)
                
                if random.randint(0, 99) < 30:
                    constraint.create_constraints_random()
                else:
                    # Slightly modify the center point
                    modified_point = center_point.copy()
                    dim = random.randint(0, self.dimension - 1)
                    if modified_point[dim] != self.value_num - 1 and dim < self.dimension // 2:
                        modified_point[dim] += 1
                    elif modified_point[dim] != 0 and dim >= self.dimension // 2:
                        modified_point[dim] -= 1
                    constraint.create_constraints_centered(modified_point)
                
                self.constraints.append(constraint)
                constraint_num += 1


class UtilitySpaceGenerator:
    def __init__(self):
        self.gradient = 100
        self.issue_data_filename = "IssueData.txt"
        self.agent_data_filename = "AgentData.txt"
        self.agent_num = 0
        self.issue_num = 0
        self.value_num = 0
        self.constraints_info = []
        self.max_width = 0
        self.max_reservation_value = 30
        self.generation_type = 0
    
    def read_config(self, input_filename: str) -> bool:
        try:
            with open(input_filename, 'r') as file:
                for line in file:
                    tokens = line.strip().split()
                    if not tokens:
                        continue
                    
                    token = tokens[0]
                    
                    if token == "Issues":
                        self.issue_num = int(tokens[1])
                    elif token == "constraints":
                        if self.issue_num == 0:
                            print("ERROR: Issues must be defined before constraints")
                            return False
                        self.constraints_info = [int(tokens[i+1]) for i in range(self.issue_num)]
                    elif token == "agentNum":
                        self.agent_num = int(tokens[1])
                    elif token == "domain":
                        self.value_num = int(tokens[1])
                    elif token == "maxWidth":
                        self.max_width = int(tokens[1])
                    elif token.endswith("GenerationType"):
                        self.generation_type = int(tokens[1])
            
            return True
        except FileNotFoundError:
            print(f"ERROR: Input file {input_filename} not found")
            return False
        except Exception as e:
            print(f"ERROR reading config file: {e}")
            return False
    
    def get_definition_data(self, filename: str, data_size: int) -> List[str]:
        data = [str(i) for i in range(data_size)]  # Default values
        
        try:
            with open(filename, 'r') as file:
                for line in file:
                    tokens = line.strip().split()
                    if len(tokens) >= 2:
                        index = int(tokens[0])
                        name = tokens[1]
                        if 0 <= index < data_size:
                            data[index] = name
        except FileNotFoundError:
            print(f"Warning: {filename} not found, using default names")
        except Exception as e:
            print(f"Warning: Error reading {filename}: {e}")
        
        return data
    
    def create_utility_space_random(self) -> List[Agent]:
        agents = []
        for i in range(self.agent_num):
            agent = Agent(i, self.constraints_info, self.value_num, 
                         self.max_width, self.gradient, self.max_reservation_value)
            agent.create_constraints_random()
            agents.append(agent)
        return agents
    
    def create_utility_space_a_hill(self) -> List[Agent]:
        agents = []
        # Create a single center point
        center_point = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        
        for i in range(self.agent_num):
            agent = Agent(i, self.constraints_info, self.value_num, 
                         self.max_width, self.gradient, self.max_reservation_value)
            
            # Slightly modify center point for each agent
            if random.randint(0, 99) < 80:
                dim = random.randint(0, self.issue_num - 1)
                if center_point[dim] != self.value_num - 1 and dim < self.issue_num // 2:
                    center_point[dim] += 1
                elif center_point[dim] != 0 and dim >= self.issue_num // 2:
                    center_point[dim] -= 1
            
            agent.create_constraints_centered(center_point)
            agents.append(agent)
        
        return agents
    
    def create_utility_space_two_hills(self) -> List[Agent]:
        agents = []
        # Create two center points
        point1 = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        point2 = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        
        for i in range(self.agent_num):
            agent = Agent(i, self.constraints_info, self.value_num, 
                         self.max_width, self.gradient, self.max_reservation_value)
            
            # Alternate between the two points
            point = point1 if i % 2 == 0 else point2
            
            if random.randint(0, 99) < 80:
                dim = random.randint(0, self.issue_num - 1)
                if point[dim] != self.value_num - 1 and dim < self.issue_num // 2:
                    point[dim] += 1
                elif point[dim] != 0 and dim >= self.issue_num // 2:
                    point[dim] -= 1
            
            agent.create_constraints_centered(point)
            agents.append(agent)
        
        return agents
    
    def create_utility_space_several_hills(self) -> List[Agent]:
        agents = []
        # Create three center points
        point1 = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        point2 = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        point3 = [random.randint(0, self.value_num - 1) for _ in range(self.issue_num)]
        
        for i in range(self.agent_num):
            agent = Agent(i, self.constraints_info, self.value_num, 
                         self.max_width, self.gradient, self.max_reservation_value)
            
            # Cycle through the three points
            if i % 3 == 0:
                point = point1
            elif i % 3 == 1:
                point = point2
            else:
                point = point3
            
            if random.randint(0, 99) < 80:
                dim = random.randint(0, self.issue_num - 1)
                if point[dim] != self.value_num - 1 and dim < self.issue_num // 2:
                    point[dim] += 1
                elif point[dim] != 0 and dim >= self.issue_num // 2:
                    point[dim] -= 1
            
            agent.create_constraints_centered(point)
            agents.append(agent)
        
        return agents
    
    def output_json(self, agents: List[Agent], issue_data: List[str], 
                   agent_data: List[str], output_filename: str):
        # Create the JSON structure
        utility_space = {
            "dimension": self.issue_num,
            "valueNumber": self.value_num,
            "agents": []
        }
        
        for i, agent in enumerate(agents):
            agent_dict = {
                "no": i,
                "name": agent_data[i] if i < len(agent_data) else str(i),
                "reservationValue": agent.reservation,
                "constraints": []
            }
            
            for j, constraint in enumerate(agent.constraints):
                constraint_dict = {
                    "no": j,
                    "cardinality": constraint.cardinality,
                    "utility": constraint.utility,
                    "minimum": {},
                    "maximum": {}
                }
                
                # Add minimum and maximum values for each issue
                for k in range(constraint.dimension):
                    if constraint.center[k] != float('-inf'):
                        issue_name = issue_data[k] if k < len(issue_data) else str(k)
                        constraint_dict["minimum"][issue_name] = constraint.min_values[k]
                        constraint_dict["maximum"][issue_name] = constraint.max_values[k]
                
                agent_dict["constraints"].append(constraint_dict)
            
            utility_space["agents"].append(agent_dict)
        
        # Write to JSON file
        with open(output_filename + ".json", 'w', encoding='utf-8') as file:
            json.dump(utility_space, file, indent=2, ensure_ascii=False)
    
    def generate(self, input_filename: str, output_filename: str):
        if not self.read_config(input_filename):
            return
        
        # Print settings
        print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
        print("<Settings>")
        print(f"Agents #: {self.agent_num}")
        print(f"Dimension #: {self.issue_num}")
        print(f"values(domain) #: {self.value_num}")
        print(f"maxWidth #: {self.max_width * 2}")
        print(f"GenerationType #: {self.generation_type}")
        print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
        
        # Generate utility functions
        if self.generation_type == 0:
            agents = self.create_utility_space_random()
        elif self.generation_type == 1:
            agents = self.create_utility_space_a_hill()
        elif self.generation_type == 2:
            agents = self.create_utility_space_two_hills()
        elif self.generation_type == 3:
            agents = self.create_utility_space_several_hills()
        else:
            print(f"ERROR: Unknown generation type {self.generation_type}")
            return
        
        # Read definition data
        issue_data = self.get_definition_data(self.issue_data_filename, self.issue_num)
        agent_data = self.get_definition_data(self.agent_data_filename, self.agent_num)
        
        # Output JSON
        self.output_json(agents, issue_data, agent_data, output_filename)
        
        print()
        print("FINISH")


def main():
    if len(sys.argv) >= 3:
        generator = UtilitySpaceGenerator()
        generator.generate(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python utility_space_generator.py [Input file name] [Output file name]")


if __name__ == "__main__":
    main()