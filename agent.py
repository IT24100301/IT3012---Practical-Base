from collections import deque
import heapq
import math


class SearchAgent:
    """An agent that forms an offline plan to target food items using uninformed 
    search algorithms (BFS, DFS, UCS) and informed search (A*).
    """

    def __init__(self, active_algo='AStar'):
        self.plan = []  # Stores the step-by-step sequence of planned actions
        self.active_algo = active_algo  # Configurable: 'BFS', 'DFS', 'UCS', or 'AStar'

    def manhattan_distance(self, pos, goal):
        """Calculates Manhattan distance: h(n) = |x1 - x2| + |y1 - y2|"""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal):
        """Calculates Euclidean distance: h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)"""
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def _get_neighbors(self, state, grid_size, walls):
        """Generates valid adjacent movements from the current (x, y) state."""
        x, y = state
        width, height = grid_size
        neighbors = []

        moves = [
            ('Up', (0, 1), 1),
            ('Down', (0, -1), 1),
            ('Left', (-1, 0), 1),
            ('Right', (1, 0), 1)
        ]

        for action, (dx, dy), cost in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                neighbors.append((action, (nx, ny), cost))

        return neighbors

    def bfs_search(self, start, target, grid_size, walls):
        """Breadth-First Search (FIFO Queue): Explores shallowest nodes first."""
        frontier = deque([(start, [])])
        reached = {start}

        while frontier:
            current_state, path = frontier.popleft()

            if current_state == target:
                return path

            for action, next_state, _ in self._get_neighbors(current_state, grid_size, walls):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append((next_state, path + [action]))

        return []

    def dfs_search(self, start, target, grid_size, walls):
        """Depth-First Search (LIFO Stack): Explores deepest nodes first."""
        frontier = [(start, [])]
        reached = {start}

        while frontier:
            current_state, path = frontier.pop()

            if current_state == target:
                return path

            for action, next_state, _ in self._get_neighbors(current_state, grid_size, walls):
                if next_state not in reached:
                    reached.add(next_state)
                    frontier.append((next_state, path + [action]))

        return []

    def ucs_search(self, start, target, grid_size, walls):
        """Uniform-Cost Search (Priority Queue): Explores lowest path cost g(n) first."""
        counter = 0
        frontier = [(0, counter, start, [])]
        heapq.heapify(frontier)
        reached = {start: 0}

        while frontier:
            cost, _, current_state, path = heapq.heappop(frontier)

            if current_state == target:
                return path

            for action, next_state, step_cost in self._get_neighbors(current_state, grid_size, walls):
                new_cost = cost + step_cost
                if next_state not in reached or new_cost < reached[next_state]:
                    reached[next_state] = new_cost
                    counter += 1
                    heapq.heappush(frontier, (new_cost, counter, next_state, path + [action]))

        return []

    def astar_search(self, start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan'):
        """A* Search: Minimizes total estimated path cost f(n) = g(n) + h(n)."""
        if heuristic_type == 'euclidean':
            h_func = self.euclidean_distance
        else:
            h_func = self.manhattan_distance

        g_start = 0
        h_start = h_func(start_pos, goal_pos)
        f_start = g_start + h_start

        counter = 0
        frontier = [(f_start, g_start, counter, start_pos, [])]
        heapq.heapify(frontier)

        reached_states = set()

        while frontier:
            f_cost, g_cost, _, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path_taken

            if current_pos in reached_states:
                continue
            reached_states.add(current_pos)

            for action, next_pos, step_cost in self._get_neighbors(current_pos, grid_size, walls):
                if next_pos not in reached_states:
                    g_new = g_cost + step_cost
                    h_new = h_func(next_pos, goal_pos)
                    f_new = g_new + h_new
                    counter += 1
                    heapq.heappush(frontier, (f_new, g_new, counter, next_pos, path_taken + [action]))

        return []

    def sense_and_act(self, percept: dict) -> str:
        # Check if standing directly on food
        if percept.get('food_here'):
            return 'Suck'

        # If the plan is empty, search for a path to the closest food item
        if not self.plan:
            start = tuple(percept['agent_pos'])
            
            # Extract food positions (compatible with 'all_food' or 'remaining_food')
            all_food = percept.get('all_food') or percept.get('remaining_food', [])
            grid_size = percept.get('grid_size', (10, 10))
            walls = set(percept.get('walls', []))

            if not all_food:
                return 'Up'  # Fallback action when no food remains

            # Find closest food pellet using Manhattan distance
            goal_pos = min(all_food, key=lambda f: self.manhattan_distance(start, f))

            # Execute matching search strategy to populate self.plan
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start, goal_pos, grid_size, walls)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start, goal_pos, grid_size, walls)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start, goal_pos, grid_size, walls)
            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(start, goal_pos, walls, grid_size, heuristic_type='manhattan')

        # Execute and return the first action from the generated plan
        if self.plan:
            return self.plan.pop(0)

        return 'Up'  # Fallback action


# --- Testing Checkpoint ---
if __name__ == "__main__":
    agent = SearchAgent(active_algo='AStar')
    
    mock_percept = {
        'agent_pos': [0, 0],
        'all_food': [(3, 4), (8, 8)],
        'grid_size': (10, 10),
        'walls': [(1, 2), (2, 2), (2, 1)],
        'food_here': False
    }

    first_action = agent.sense_and_act(mock_percept)
    print(f"First Planned Action: {first_action}")
    print(f"Remaining Steps in Plan: {agent.plan}")