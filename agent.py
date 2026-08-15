from collections import deque
import heapq


class SearchAgent:
    """An agent that forms an offline plan to target food items using uninformed 
    search algorithms (BFS, DFS, UCS) and executes it step-by-step.
    """

    def __init__(self, active_algo='BFS'):
        self.plan = []  # Stores the step-by-step sequence of planned actions
        self.active_algo = active_algo  # Configurable: 'BFS', 'DFS', or 'UCS'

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

    def sense_and_act(self, percept: dict) -> str:
        # Check if standing directly on food
        if percept.get('food_here'):
            return 'Suck'

        # If the plan is empty, search for a path to the closest food item
        if not self.plan:
            start = tuple(percept['agent_pos'])
            all_food = percept.get('all_food', [])
            grid_size = percept.get('grid_size', (10, 10))
            walls = set(percept.get('walls', []))

            if not all_food:
                return 'Up'  # Default fallback when no food remains

            # Find closest food pellet using Manhattan distance
            target = min(all_food, key=lambda f: abs(f[0] - start[0]) + abs(f[1] - start[1]))

            # Execute matching search strategy to populate self.plan
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start, target, grid_size, walls)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start, target, grid_size, walls)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start, target, grid_size, walls)

        # Execute and return the first action from the generated plan
        if self.plan:
            return self.plan.pop(0)

        return 'Up'  # Fallback action