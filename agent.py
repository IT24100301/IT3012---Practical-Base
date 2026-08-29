from collections import deque
import heapq
import math

from logic_engine import KnowledgeBase


class SearchAgent:
    """A Goal-Based/Planning Agent implementing BFS, DFS, UCS, and A*."""

    def __init__(self, active_algo='BFS'):
        self.plan = []
        self.active_algo = active_algo

        # ========================================================
        # Knowledge Base
        # ========================================================

        self.kb = KnowledgeBase()

        # Rule 1:
        # TargetVisible AND HasDust -> SafeToEngage
        self.kb.tell_rule(
            ['TargetVisible', 'HasDust'],
            'SafeToEngage'
        )

        # Rule 2:
        # SafeToEngage AND BloodseekerMissing -> Retreat
        self.kb.tell_rule(
            ['SafeToEngage', 'BloodseekerMissing'],
            'Retreat'
        )

    # ============================================================
    # POSITION NORMALIZATION
    # ============================================================

    def normalize_position(self, position):
        """
        Convert a position such as [x, y] into (x, y).

        This prevents 'unhashable type: list' errors when positions
        are stored in sets or dictionaries.
        """

        return tuple(position)

    # ============================================================
    # SUCCESSOR GENERATION
    # ============================================================

    def get_successors(
        self,
        state,
        walls,
        grid_width,
        grid_height
    ):
        """Generate valid neighbouring states and their actions."""

        state = self.normalize_position(state)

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
            if not (
                0 <= nx < grid_width
                and
                0 <= ny < grid_height
            ):
                continue

            # Check walls
            if (nx, ny) in walls:
                continue

            successors.append(
                ((nx, ny), action)
            )

        return successors

    # ============================================================
    # FIND CLOSEST FOOD
    # ============================================================

    def find_closest_food(
        self,
        start_pos,
        food_list
    ):
        """Find the closest food pellet using Manhattan distance."""

        start_pos = self.normalize_position(start_pos)

        if not food_list:
            return None

        food_list = [
            self.normalize_position(food)
            for food in food_list
        ]

        return min(
            food_list,
            key=lambda food:
                abs(start_pos[0] - food[0])
                +
                abs(start_pos[1] - food[1])
        )

    # ============================================================
    # HEURISTIC FUNCTIONS
    # ============================================================

    def manhattan_distance(self, pos, goal):
        """
        Manhattan distance:

        h(n) = |x1 - x2| + |y1 - y2|
        """

        pos = self.normalize_position(pos)
        goal = self.normalize_position(goal)

        return int(
            abs(pos[0] - goal[0])
            +
            abs(pos[1] - goal[1])
        )

    def euclidean_distance(self, pos, goal):
        """
        Euclidean distance:

        h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        """

        pos = self.normalize_position(pos)
        goal = self.normalize_position(goal)

        return math.sqrt(
            (pos[0] - goal[0]) ** 2
            +
            (pos[1] - goal[1]) ** 2
        )

    # ============================================================
    # KNOWLEDGE BASE TILE CHECK
    # ============================================================

    def is_tile_feasible(self, tile, percept):
        """
        Check whether a tile is logically safe.

        Rules:

            TargetVisible + HasDust
                    -> SafeToEngage

            SafeToEngage + BloodseekerMissing
                    -> Retreat

        If Retreat is deduced, the tile is infeasible.
        """

        tile = self.normalize_position(tile)

        # Clear previous facts.
        self.kb.clear_facts()

        target_visible = False
        has_dust = False
        bloodseeker_missing = False

        # ========================================================
        # TargetVisible
        # ========================================================

        if 'target_visible' in percept:

            data = percept['target_visible']

            if isinstance(data, dict):

                target_visible = bool(
                    data.get(tile, False)
                )

            elif isinstance(data, (list, set, tuple)):

                # Handle a list of coordinates.
                try:
                    target_visible = (
                        tile in {
                            self.normalize_position(item)
                            for item in data
                        }
                    )
                except (TypeError, ValueError):
                    target_visible = False

            else:

                target_visible = bool(data)

        elif 'target_visible_tiles' in percept:

            try:
                target_visible = (
                    tile in {
                        self.normalize_position(item)
                        for item
                        in percept['target_visible_tiles']
                    }
                )
            except (TypeError, ValueError):
                target_visible = False

        # ========================================================
        # HasDust
        # ========================================================

        if 'has_dust' in percept:

            data = percept['has_dust']

            if isinstance(data, dict):

                has_dust = bool(
                    data.get(tile, False)
                )

            elif isinstance(data, (list, set, tuple)):

                try:
                    has_dust = (
                        tile in {
                            self.normalize_position(item)
                            for item in data
                        }
                    )
                except (TypeError, ValueError):
                    has_dust = False

            else:

                has_dust = bool(data)

        elif 'dust_tiles' in percept:

            try:
                has_dust = (
                    tile in {
                        self.normalize_position(item)
                        for item
                        in percept['dust_tiles']
                    }
                )
            except (TypeError, ValueError):
                has_dust = False

        # ========================================================
        # BloodseekerMissing
        # ========================================================

        if 'bloodseeker_missing' in percept:

            data = percept['bloodseeker_missing']

            if isinstance(data, dict):

                bloodseeker_missing = bool(
                    data.get(tile, False)
                )

            elif isinstance(data, (list, set, tuple)):

                try:
                    bloodseeker_missing = (
                        tile in {
                            self.normalize_position(item)
                            for item in data
                        }
                    )
                except (TypeError, ValueError):
                    bloodseeker_missing = False

            else:

                bloodseeker_missing = bool(data)

        elif 'bloodseeker_missing_tiles' in percept:

            try:
                bloodseeker_missing = (
                    tile in {
                        self.normalize_position(item)
                        for item
                        in percept['bloodseeker_missing_tiles']
                    }
                )
            except (TypeError, ValueError):
                bloodseeker_missing = False

        # ========================================================
        # Add facts to Knowledge Base
        # ========================================================

        if target_visible:
            self.kb.tell_fact(
                'TargetVisible'
            )

        if has_dust:
            self.kb.tell_fact(
                'HasDust'
            )

        if bloodseeker_missing:
            self.kb.tell_fact(
                'BloodseekerMissing'
            )

        # ========================================================
        # Forward Chaining
        # ========================================================

        self.kb.forward_chain()

        # ========================================================
        # Retreat means tile is infeasible
        # ========================================================

        if 'Retreat' in self.kb.facts:
            return False

        return True

    # ============================================================
    # A* SEARCH
    # ============================================================

    def astar_search(
        self,
        start_pos,
        goal_pos,
        walls,
        width,
        height,
        heuristic_type='manhattan',
        percept=None
    ):
        """
        A* Search.

        f(n) = g(n) + h(n)

        The Knowledge Base is consulted before a neighbour is
        added to the frontier.
        """

        if percept is None:
            percept = {}

        # --------------------------------------------------------
        # Normalize positions
        # --------------------------------------------------------

        start_pos = self.normalize_position(start_pos)
        goal_pos = self.normalize_position(goal_pos)

        # Normalize walls
        walls = {
            self.normalize_position(wall)
            for wall in walls
        }

        # --------------------------------------------------------
        # Select heuristic
        # --------------------------------------------------------

        if heuristic_type == 'manhattan':

            heuristic_func = (
                self.manhattan_distance
            )

        elif heuristic_type == 'euclidean':

            heuristic_func = (
                self.euclidean_distance
            )

        else:

            raise ValueError(
                "heuristic_type must be "
                "'manhattan' or 'euclidean'"
            )

        # --------------------------------------------------------
        # Priority queue
        # --------------------------------------------------------

        frontier = []

        # Expanded states
        reached_states = set()

        # Starting costs
        g_cost = 0

        h_cost = heuristic_func(
            start_pos,
            goal_pos
        )

        f_cost = g_cost + h_cost

        # Tie-breaker
        counter = 0

        heapq.heappush(
            frontier,
            (
                f_cost,
                g_cost,
                counter,
                start_pos,
                []
            )
        )

        # ========================================================
        # Main A* Loop
        # ========================================================

        while frontier:

            (
                f_cost,
                g_cost,
                _,
                current_pos,
                path_taken
            ) = heapq.heappop(frontier)

            # Normalize again for safety
            current_pos = self.normalize_position(
                current_pos
            )

            # ----------------------------------------------------
            # Goal test
            # ----------------------------------------------------

            if current_pos == goal_pos:
                return path_taken

            # ----------------------------------------------------
            # Already expanded?
            # ----------------------------------------------------

            if current_pos in reached_states:
                continue

            reached_states.add(
                current_pos
            )

            # ----------------------------------------------------
            # Generate neighbours
            # ----------------------------------------------------

            for next_state, action in self.get_successors(
                current_pos,
                walls,
                width,
                height
            ):

                next_state = self.normalize_position(
                    next_state
                )

                # Already expanded
                if next_state in reached_states:
                    continue

                # =================================================
                # KNOWLEDGE BASE CHECK
                # =================================================

                if not self.is_tile_feasible(
                    next_state,
                    percept
                ):
                    # Retreat was deduced.
                    #
                    # Do NOT add this tile to the frontier.
                    continue

                # ------------------------------------------------
                # Movement cost
                # ------------------------------------------------

                g_new = g_cost + 1

                # ------------------------------------------------
                # Heuristic
                # ------------------------------------------------

                h_new = heuristic_func(
                    next_state,
                    goal_pos
                )

                # ------------------------------------------------
                # A* evaluation
                # ------------------------------------------------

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

    # ============================================================
    # BFS
    # ============================================================

    def bfs_search(
        self,
        start,
        goal,
        walls,
        width,
        height
    ):
        """Breadth-First Search."""

        start = self.normalize_position(start)
        goal = self.normalize_position(goal)

        walls = {
            self.normalize_position(wall)
            for wall in walls
        }

        frontier = deque()

        frontier.append(
            (
                start,
                []
            )
        )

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

                    reached.add(
                        next_state
                    )

                    frontier.append(
                        (
                            next_state,
                            path + [action]
                        )
                    )

        return []

    # ============================================================
    # DFS
    # ============================================================

    def dfs_search(
        self,
        start,
        goal,
        walls,
        width,
        height
    ):
        """Depth-First Search."""

        start = self.normalize_position(start)
        goal = self.normalize_position(goal)

        walls = {
            self.normalize_position(wall)
            for wall in walls
        }

        frontier = [
            (
                start,
                []
            )
        ]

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

                    reached.add(
                        next_state
                    )

                    frontier.append(
                        (
                            next_state,
                            path + [action]
                        )
                    )

        return []

    # ============================================================
    # UCS
    # ============================================================

    def ucs_search(
        self,
        start,
        goal,
        walls,
        width,
        height
    ):
        """Uniform-Cost Search."""

        start = self.normalize_position(start)
        goal = self.normalize_position(goal)

        walls = {
            self.normalize_position(wall)
            for wall in walls
        }

        frontier = []

        counter = 0

        heapq.heappush(
            frontier,
            (
                0,
                counter,
                start,
                []
            )
        )

        reached = {
            start: 0
        }

        while frontier:

            cost, _, state, path = (
                heapq.heappop(frontier)
            )

            if state == goal:
                return path

            if cost > reached.get(
                state,
                float('inf')
            ):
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
                    or
                    new_cost < reached[next_state]
                ):

                    reached[next_state] = (
                        new_cost
                    )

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

    # ============================================================
    # DECISION LOOP
    # ============================================================

    def sense_and_act(self, percept: dict) -> str:
        """Plan and execute actions toward the closest food."""

        # --------------------------------------------------------
        # Food at current location
        # --------------------------------------------------------

        if percept['food_here']:

            self.plan = []

            return 'Suck'

        # --------------------------------------------------------
        # Generate plan if necessary
        # --------------------------------------------------------

        if not self.plan:

            # IMPORTANT:
            # Convert agent position to tuple.
            start_pos = self.normalize_position(
                percept['agent_pos']
            )

            # ----------------------------------------------------
            # Food
            # ----------------------------------------------------

            food_list = [
                self.normalize_position(food)
                for food in percept['all_food']
            ]

            # ----------------------------------------------------
            # Grid
            # ----------------------------------------------------

            width, height = percept['grid_size']

            # ----------------------------------------------------
            # Walls
            # ----------------------------------------------------

            walls = {
                self.normalize_position(wall)
                for wall in percept['walls']
            }

            # ----------------------------------------------------
            # Find closest food
            # ----------------------------------------------------

            goal_pos = self.find_closest_food(
                start_pos,
                food_list
            )

            # No food remains
            if goal_pos is None:
                return 'Suck'

            # ====================================================
            # Select Algorithm
            # ====================================================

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
                    heuristic_type='manhattan',
                    percept=percept
                )

            else:

                return 'Suck'

        # --------------------------------------------------------
        # Execute next action
        # --------------------------------------------------------

        if self.plan:

            return self.plan.pop(0)

        # No path available
        return 'Suck'


# ================================================================
# TESTING
# ================================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEARCH AGENT TESTS")
    print("=" * 60)

    # ------------------------------------------------------------
    # Create A* agent
    # ------------------------------------------------------------

    agent = SearchAgent(
        active_algo='AStar'
    )

    print("\nAgent algorithm:")
    print(agent.active_algo)

    # ------------------------------------------------------------
    # Heuristic tests
    # ------------------------------------------------------------

    mock_start = [0, 0]
    mock_goal = [3, 4]

    manhattan_result = (
        agent.manhattan_distance(
            mock_start,
            mock_goal
        )
    )

    euclidean_result = (
        agent.euclidean_distance(
            mock_start,
            mock_goal
        )
    )

    print("\nHeuristic Tests:")

    print(
        "Manhattan Distance:",
        manhattan_result
    )

    print(
        "Expected: 7"
    )

    print(
        "Euclidean Distance:",
        euclidean_result
    )

    print(
        "Expected: 5.0"
    )

    # ------------------------------------------------------------
    # A* test
    # ------------------------------------------------------------

    test_path = agent.astar_search(
        start_pos=[0, 0],
        goal_pos=[3, 0],
        walls=set(),
        width=5,
        height=5,
        heuristic_type='manhattan',
        percept={}
    )

    print("\nA* Test:")

    print(
        "Path:",
        test_path
    )

    print(
        "Path length:",
        len(test_path)
    )

    print(
        "Expected path length: 3"
    )

    # ------------------------------------------------------------
    # Safe tile test
    # ------------------------------------------------------------

    print("\nKnowledge Base Test:")

    safe_percept = {
        'target_visible_tiles': [
            [1, 0]
        ],
        'dust_tiles': [
            [1, 0]
        ]
    }

    safe_result = agent.is_tile_feasible(
        [1, 0],
        safe_percept
    )

    print(
        "Safe tile feasible:",
        safe_result
    )

    print(
        "KB facts:",
        agent.kb.facts
    )

    # ------------------------------------------------------------
    # Unsafe tile test
    # ------------------------------------------------------------

    unsafe_percept = {
        'target_visible_tiles': [
            [2, 0]
        ],
        'dust_tiles': [
            [2, 0]
        ],
        'bloodseeker_missing_tiles': [
            [2, 0]
        ]
    }

    unsafe_result = agent.is_tile_feasible(
        [2, 0],
        unsafe_percept
    )

    print(
        "Unsafe tile feasible:",
        unsafe_result
    )

    print(
        "KB facts:",
        agent.kb.facts
    )

    print("\nExpected:")

    print(
        "Safe tile feasible: True"
    )

    print(
        "Unsafe tile feasible: False"
    )

    print(
        "Retreat should appear in KB facts "
        "for unsafe tile."
    )

    print("\n" + "=" * 60)
    print("TESTS COMPLETE")
    print("=" * 60)
