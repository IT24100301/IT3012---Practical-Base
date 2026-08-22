import random
from collections import deque
import heapq
import math


class SearchAgent:
    """A Goal-Based/Planning Agent implementing BFS, DFS, UCS, and A*."""

    def __init__(self):
        self.plan = []
        self.active_algo = 'BFS'

    def get_successors(self, state, walls, grid_width, grid_height):
        """Generate valid neighbouring states and their actions."""
        x, y = state

        moves = {
            'Up': (x, y + 1),
            'Down': (x, y - 1),
            'Left': (x - 1, y),
            'Right': (x + 1, y)
        }

        successors = []

        for action, (nx, ny) in moves.items():
            # Check grid boundaries
            if not (0 <= nx < grid_width and 0 <= ny < grid_height):
                continue

            # Check walls
            if (nx, ny) in walls:
                continue

            successors.append(((nx, ny), action))

        return successors

    def find_closest_food(self, start_pos, food_list):
        """Find the food pellet closest to the agent using Manhattan distance."""
        if not food_list:
            return None

        return min(
            food_list,
            key=lambda food:
                abs(start_pos[0] - food[0]) +
                abs(start_pos[1] - food[1])
        )

    # Step 1.1: Implementing the Heuristic Functions

    def manhattan_distance(self, pos, goal):
        """
        Calculate Manhattan distance:
        h(n) = |x1 - x2| + |y1 - y2|
        """
        return int(
            abs(pos[0] - goal[0]) +
            abs(pos[1] - goal[1])
        )

    def euclidean_distance(self, pos, goal):
        """
        Calculate Euclidean distance:
        h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        """
        return math.sqrt(
            (pos[0] - goal[0]) ** 2 +
            (pos[1] - goal[1]) ** 2
        )

  
    # Step 1.2: Implementing A* Search

    def astar_search(
        self,
        start_pos,
        goal_pos,
        walls,
        width,
        height,
        heuristic_type='manhattan'
    ):
        """
        A* Search Algorithm.

        f(n) = g(n) + h(n)

        Returns a list of actions from start_pos to goal_pos.
        """

        # Select the heuristic function
        if heuristic_type == 'manhattan':
            heuristic_func = self.manhattan_distance
        elif heuristic_type == 'euclidean':
            heuristic_func = self.euclidean_distance
        else:
            raise ValueError(
                "heuristic_type must be 'manhattan' or 'euclidean'"
            )

        # Priority queue
        frontier = []

        # States that have already been expanded
        reached_states = set()

        # Starting node
        g_cost = 0
        h_cost = heuristic_func(start_pos, goal_pos)
        f_cost = g_cost + h_cost

        # Counter is used only as a tie-breaker for heapq.
        counter = 0

        heapq.heappush(
            frontier,
            (f_cost, g_cost, counter, start_pos, [])
        )

        while frontier:
            # Get the node with the lowest f-cost
            f_cost, g_cost, _, current_pos, path_taken = heapq.heappop(
                frontier
            )

            # Goal test
            if current_pos == goal_pos:
                return path_taken

            # Skip states that have already been expanded
            if current_pos in reached_states:
                continue

            reached_states.add(current_pos)

            # Expand the current node
            for next_state, action in self.get_successors(
                current_pos,
                walls,
                width,
                height
            ):

                if next_state in reached_states:
                    continue

                # Every movement has a cost of 1
                g_new = g_cost + 1

                # Calculate heuristic
                h_new = heuristic_func(next_state, goal_pos)

                # A* evaluation function
                f_new = g_new + h_new

                counter += 1

                heapq.heappush(
                    frontier,
                    (
                        f_new,
                        g_new,
                        counter,
                        next_state,
                        path_taken + [action]
                    )
                )

        # No path found
        return []

    
    # Standard Uninformed Search Strategies
    def bfs_search(self, start, goal, walls, width, height):
        """Breadth-First Search."""
        frontier = deque()
        frontier.append((start, []))

        reached = {start}

        while frontier:
            state, path = frontier.popleft()

            if state == goal:
                return path

            for next_state, action in self.get_successors(
                state,
                walls,
                width,
                height
            ):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append(
                        (next_state, path + [action])
                    )

        return []

    def dfs_search(self, start, goal, walls, width, height):
        """Depth-First Search."""
        frontier = [(start, [])]
        reached = {start}

        while frontier:
            state, path = frontier.pop()

            if state == goal:
                return path

            for next_state, action in self.get_successors(
                state,
                walls,
                width,
                height
            ):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append(
                        (next_state, path + [action])
                    )

        return []

    def ucs_search(self, start, goal, walls, width, height):
        """Uniform-Cost Search."""
        frontier = []
        counter = 0

        heapq.heappush(
            frontier,
            (0, counter, start, [])
        )

        reached = {start: 0}

        while frontier:
            cost, _, state, path = heapq.heappop(frontier)

            if state == goal:
                return path

            if cost > reached.get(state, float('inf')):
                continue

            for next_state, action in self.get_successors(
                state,
                walls,
                width,
                height
            ):
                new_cost = cost + 1

                if (
                    next_state not in reached
                    or new_cost < reached[next_state]
                ):
                    reached[next_state] = new_cost

                    counter += 1

                    heapq.heappush(
                        frontier,
                        (
                            new_cost,
                            counter,
                            next_state,
                            path + [action]
                        )
                    )

        return []

    # Step 1.3: Integrating A* into the Decision Loop

    def sense_and_act(self, percept: dict) -> str:
        """Plan and execute actions toward the closest food."""

        # If food is at the current position, collect it.
        if percept['food_here']:
            self.plan = []
            return 'Suck'

        # Generate a new plan if there is no existing plan.
        if not self.plan:

            start_pos = percept['agent_pos']

            # The supplied VisualGridHuntGame exposes all food as 'all_food'.
            food_list = [
                tuple(food)
                for food in percept['all_food']
            ]

            width, height = percept['grid_size']

            walls = {
                tuple(wall)
                for wall in percept['walls']
            }

            # Select the closest food as the goal.
            goal_pos = self.find_closest_food(
                start_pos,
                food_list
            )

            # No food remains.
            if goal_pos is None:
                return 'Suck'

            # Select the search algorithm.
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(
                    start_pos,
                    goal_pos,
                    walls,
                    width,
                    height
                )

            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(
                    start_pos,
                    goal_pos,
                    walls,
                    width,
                    height
                )

            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(
                    start_pos,
                    goal_pos,
                    walls,
                    width,
                    height
                )

            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(
                    start_pos,
                    goal_pos,
                    walls,
                    width,
                    height,
                    heuristic_type='manhattan'
                )

            else:
                return 'Suck'

        # Execute the next action in the plan.
        if self.plan:
            return self.plan.pop(0)

        # No path available.
        return 'Suck'


# Step 1.1: Testing Checkpoint

if __name__ == "__main__":

    agent = SearchAgent()

    mock_start = (0, 0)
    mock_goal = (3, 4)

    manhattan_result = agent.manhattan_distance(
        mock_start,
        mock_goal
    )

    euclidean_result = agent.euclidean_distance(
        mock_start,
        mock_goal
    )

    print("Testing Checkpoint:")
    print(
        f"Manhattan Distance Result: "
        f"{manhattan_result} "
    )

    print(
        f"Euclidean Distance Result: "
        f"{euclidean_result} "
    )

    # Additional A* test
    test_path = agent.astar_search(
        start_pos=(0, 0),
        goal_pos=(3, 0),
        walls=set(),
        width=5,
        height=5,
        heuristic_type='manhattan'
    )

    print("\nA* Test:")
    print(f"Path: {test_path}")
    print(f"Path length: {len(test_path)}")
    print("Expected path length: 3")