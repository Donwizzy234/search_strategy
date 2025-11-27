import heapq
import time
from collections import deque
import random

class SearchNode:
    def __init__(self, state, parent=None, action=None, cost=0, depth=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.cost = cost
        self.depth = depth
    
    def __lt__(self, other):
        return self.cost < other.cost

class SearchProblem:
    def __init__(self, initial_state, goal_state=None):
        self.initial_state = initial_state
        self.goal_state = goal_state
    
    def get_actions(self, state):
        """Return possible actions from given state"""
        raise NotImplementedError
    
    def get_result(self, state, action):
        """Return new state after applying action"""
        raise NotImplementedError
    
    def is_goal(self, state):
        """Check if state is goal state"""
        return state == self.goal_state
    
    def get_cost(self, state, action):
        """Return cost of taking action from state"""
        return 1

class EightPuzzle(SearchProblem):
    def __init__(self, initial_state=None, goal_state=None):
        if goal_state is None:
            goal_state = (1, 2, 3, 4, 5, 6, 7, 8, 0)  # 0 represents blank
        
        super().__init__(initial_state or (1, 2, 3, 4, 5, 6, 7, 8, 0), goal_state)
        
        if initial_state is None:
            self.initial_state = self.generate_solvable_state()
    
    def generate_solvable_state(self):
        """Generate a solvable 8-puzzle state"""
        state = list(self.goal_state)
        for _ in range(20):  # Make 20 random moves
            blank_pos = state.index(0)
            moves = self.get_blank_moves(blank_pos)
            move = random.choice(moves)
            new_blank_pos = blank_pos + move
            state[blank_pos], state[new_blank_pos] = state[new_blank_pos], state[blank_pos]
        return tuple(state)
    
    def get_blank_moves(self, blank_pos):
        """Get possible moves for blank tile"""
        moves = []
        if blank_pos % 3 > 0:  # Can move left
            moves.append(-1)
        if blank_pos % 3 < 2:  # Can move right
            moves.append(1)
        if blank_pos // 3 > 0:  # Can move up
            moves.append(-3)
        if blank_pos // 3 < 2:  # Can move down
            moves.append(3)
        return moves
    
    def get_actions(self, state):
        blank_pos = state.index(0)
        return self.get_blank_moves(blank_pos)
    
    def get_result(self, state, action):
        state_list = list(state)
        blank_pos = state_list.index(0)
        new_blank_pos = blank_pos + action
        
        # Swap blank with adjacent tile
        state_list[blank_pos], state_list[new_blank_pos] = state_list[new_blank_pos], state_list[blank_pos]
        return tuple(state_list)
    
    def display_state(self, state):
        """Display the 8-puzzle state"""
        print("+---+---+---+")
        for i in range(3):
            row = state[i*3:(i+1)*3]
            print("|", end="")
            for cell in row:
                if cell == 0:
                    print("   |", end="")
                else:
                    print(f" {cell} |", end="")
            print("\n+---+---+---+")

class UninformedSearch:
    def __init__(self, problem):
        self.problem = problem
        self.nodes_expanded = 0
        self.max_frontier = 0
    
    def breadth_first_search(self):
        """BFS - expands shallowest nodes first"""
        print("Running Breadth-First Search...")
        start_time = time.time()
        
        node = SearchNode(self.problem.initial_state)
        if self.problem.is_goal(node.state):
            return self.solution(node), self.get_stats(start_time)
        
        frontier = deque([node])
        explored = set([node.state])
        
        while frontier:
            self.max_frontier = max(self.max_frontier, len(frontier))
            node = frontier.popleft()
            self.nodes_expanded += 1
            
            for action in self.problem.get_actions(node.state):
                child_state = self.problem.get_result(node.state, action)
                if child_state not in explored:
                    child_node = SearchNode(child_state, node, action, 
                                            node.cost + self.problem.get_cost(node.state, action),
                                            node.depth + 1)
                    
                    if self.problem.is_goal(child_state):
                        return self.solution(child_node), self.get_stats(start_time)
                    
                    frontier.append(child_node)
                    explored.add(child_state)
        
        return None, self.get_stats(start_time)
    
    def depth_first_search(self, limit=50):
        """DFS - expands deepest nodes first"""
        print("Running Depth-First Search...")
        start_time = time.time()
        
        node = SearchNode(self.problem.initial_state)
        if self.problem.is_goal(node.state):
            return self.solution(node), self.get_stats(start_time)
        
        frontier = [node]
        explored = set([node.state])
        
        while frontier:
            self.max_frontier = max(self.max_frontier, len(frontier))
            node = frontier.pop()
            self.nodes_expanded += 1
            
            if node.depth >= limit:
                continue
                
            for action in self.problem.get_actions(node.state):
                child_state = self.problem.get_result(node.state, action)
                if child_state not in explored:
                    child_node = SearchNode(child_state, node, action,
                                            node.cost + self.problem.get_cost(node.state, action),
                                            node.depth + 1)
                    
                    if self.problem.is_goal(child_state):
                        return self.solution(child_node), self.get_stats(start_time)
                    
                    frontier.append(child_node)
                    explored.add(child_state)
        
        return None, self.get_stats(start_time)
    
    def depth_limited_search(self, limit):
        """Depth-Limited Search - DFS with depth limit"""
        print(f"Running Depth-Limited Search (limit={limit})...")
        start_time = time.time()
        
        def recursive_dls(node, limit):
            self.nodes_expanded += 1
            if self.problem.is_goal(node.state):
                return node
            elif node.depth == limit:
                return 'cutoff'
            else:
                cutoff_occurred = False
                for action in self.problem.get_actions(node.state):
                    child_state = self.problem.get_result(node.state, action)
                    child_node = SearchNode(child_state, node, action,
                                            node.cost + self.problem.get_cost(node.state, action),
                                            node.depth + 1)
                    result = recursive_dls(child_node, limit)
                    if result == 'cutoff':
                        cutoff_occurred = True
                    elif result is not None:
                        return result
                return 'cutoff' if cutoff_occurred else None
        
        result = recursive_dls(SearchNode(self.problem.initial_state), limit)
        if result == 'cutoff':
            return None, self.get_stats(start_time)
        elif result is None:
            return None, self.get_stats(start_time)
        else:
            return self.solution(result), self.get_stats(start_time)
    
    def iterative_deepening_search(self, max_depth=100):
        """Iterative Deepening Search - combines BFS completeness with DFS memory efficiency"""
        print("Running Iterative Deepening Search...")
        start_time = time.time()
        
        for depth in range(max_depth):
            print(f"  Trying depth limit: {depth}")
            solution, stats = self.depth_limited_search(depth)
            if solution is not None:
                stats['iterations'] = depth + 1
                return solution, stats
        
        return None, self.get_stats(start_time)
    
    def uniform_cost_search(self):
        """Uniform Cost Search - expands node with lowest path cost"""
        print("Running Uniform Cost Search...")
        start_time = time.time()
        
        node = SearchNode(self.problem.initial_state)
        frontier = []
        heapq.heappush(frontier, (node.cost, id(node), node))
        explored = set()
        
        while frontier:
            self.max_frontier = max(self.max_frontier, len(frontier))
            _, _, node = heapq.heappop(frontier)
            
            if self.problem.is_goal(node.state):
                return self.solution(node), self.get_stats(start_time)
            
            if node.state not in explored:
                explored.add(node.state)
                self.nodes_expanded += 1
                
                for action in self.problem.get_actions(node.state):
                    child_state = self.problem.get_result(node.state, action)
                    child_cost = node.cost + self.problem.get_cost(node.state, action)
                    child_node = SearchNode(child_state, node, action, child_cost, node.depth + 1)
                    
                    if child_state not in explored:
                        heapq.heappush(frontier, (child_node.cost, id(child_node), child_node))
        
        return None, self.get_stats(start_time)
    
    def bidirectional_search(self):
        """Bidirectional Search - searches from both start and goal simultaneously"""
        print("Running Bidirectional Search...")
        start_time = time.time()
        
        # Forward search
        forward_node = SearchNode(self.problem.initial_state)
        forward_frontier = deque([forward_node])
        forward_explored = {forward_node.state: forward_node}
        
        # Backward search
        backward_node = SearchNode(self.problem.goal_state)
        backward_frontier = deque([backward_node])
        backward_explored = {backward_node.state: backward_node}
        
        while forward_frontier and backward_frontier:
            # Expand forward
            self.max_frontier = max(self.max_frontier, len(forward_frontier) + len(backward_frontier))
            forward_node = forward_frontier.popleft()
            self.nodes_expanded += 1
            
            for action in self.problem.get_actions(forward_node.state):
                child_state = self.problem.get_result(forward_node.state, action)
                if child_state not in forward_explored:
                    child_node = SearchNode(child_state, forward_node, action)
                    forward_frontier.append(child_node)
                    forward_explored[child_state] = child_node
                    
                    # Check for intersection
                    if child_state in backward_explored:
                        # Found meeting point
                        return self.bidirectional_solution(child_node, backward_explored[child_state]), self.get_stats(start_time)
            
            # Expand backward
            backward_node = backward_frontier.popleft()
            self.nodes_expanded += 1
            
            # For backward search, we need to find predecessors
            for action in self.problem.get_actions(backward_node.state):
                # Reverse the action to find predecessor
                reverse_action = -action
                parent_state = self.problem.get_result(backward_node.state, reverse_action)
                if parent_state not in backward_explored:
                    parent_node = SearchNode(parent_state, backward_node, reverse_action)
                    backward_frontier.append(parent_node)
                    backward_explored[parent_state] = parent_node
                    
                    # Check for intersection
                    if parent_state in forward_explored:
                        # Found meeting point
                        return self.bidirectional_solution(forward_explored[parent_state], parent_node), self.get_stats(start_time)
        
        return None, self.get_stats(start_time)
    
    def bidirectional_solution(self, forward_node, backward_node):
        """Combine forward and backward paths"""
        # Build path from start to meeting point
        path1 = []
        node = forward_node
        while node.parent:
            path1.append(node.action)
            node = node.parent
        path1.reverse()
        
        # Build path from meeting point to goal (in reverse)
        path2 = []
        node = backward_node.parent  # Skip the meeting point itself
        while node:
            # Reverse the action for the backward path
            path2.append(-node.action if node.action else None)
            node = node.parent
        
        return path1 + path2
    
    def solution(self, node):
        """Extract solution path from goal node"""
        path = []
        while node.parent:
            path.append(node.action)
            node = node.parent
        path.reverse()
        return path
    
    def get_stats(self, start_time):
        """Get search statistics"""
        return {
            'time': time.time() - start_time,
            'nodes_expanded': self.nodes_expanded,
            'max_frontier': self.max_frontier
        }

def print_solution_info(solution, stats, problem):
    """Print information about the solution"""
    print("\n" + "="*50)
    if solution is None:
        print("NO SOLUTION FOUND")
    else:
        print(f"SOLUTION FOUND!")
        print(f"Path length: {len(solution)} steps")
        print(f"Solution path: {solution}")
        
        # Display the solution step by step
        print("\nStep-by-step solution:")
        state = problem.initial_state
        print("Initial state:")
        problem.display_state(state)
        
        for i, action in enumerate(solution, 1):
            state = problem.get_result(state, action)
            print(f"\nStep {i} (Action: {action}):")
            problem.display_state(state)
    
    print(f"\nSearch Statistics:")
    print(f"Time: {stats['time']:.4f} seconds")
    print(f"Nodes expanded: {stats['nodes_expanded']}")
    print(f"Maximum frontier size: {stats['max_frontier']}")
    if 'iterations' in stats:
        print(f"Iterations: {stats['iterations']}")
    print("="*50)

def main():
    """Interactive demonstration of uninformed search strategies"""
    print("UNINFORMED SEARCH STRATEGIES DEMONSTRATION")
    print("=" * 50)
    
    while True:
        print("\nChoose a problem:")
        print("1. 8-Puzzle (default)")
        print("2. Custom 8-Puzzle state")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '3':
            print("Goodbye!")
            break
        
        if choice == '2':
            print("\nEnter a custom 8-puzzle state (9 numbers, 0 for blank, space separated):")
            try:
                state_input = input("State: ").strip().split()
                custom_state = tuple(int(x) for x in state_input)
                if len(custom_state) != 9 or set(custom_state) != set(range(9)):
                    raise ValueError("Invalid state")
                problem = EightPuzzle(initial_state=custom_state)
            except:
                print("Invalid input! Using random state instead.")
                problem = EightPuzzle()
        else:
            problem = EightPuzzle()
        
        print("\nInitial state:")
        problem.display_state(problem.initial_state)
        print("\nGoal state:")
        problem.display_state(problem.goal_state)
        
        while True:
            print("\nChoose a search strategy:")
            print("1. Breadth-First Search (BFS)")
            print("2. Depth-First Search (DFS)")
            print("3. Depth-Limited Search")
            print("4. Iterative Deepening Search")
            print("5. Uniform Cost Search")
            print("6. Bidirectional Search")
            print("7. Run All Strategies")
            print("8. Back to problem selection")
            
            strategy_choice = input("\nEnter your choice (1-8): ").strip()
            
            if strategy_choice == '8':
                break
            
            searcher = UninformedSearch(problem)
            
            if strategy_choice == '1':
                solution, stats = searcher.breadth_first_search()
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '2':
                solution, stats = searcher.depth_first_search(limit=30)
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '3':
                limit = int(input("Enter depth limit: "))
                solution, stats = searcher.depth_limited_search(limit)
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '4':
                solution, stats = searcher.iterative_deepening_search()
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '5':
                solution, stats = searcher.uniform_cost_search()
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '6':
                solution, stats = searcher.bidirectional_search()
                print_solution_info(solution, stats, problem)
            
            elif strategy_choice == '7':
                print("\nRunning all search strategies...")
                strategies = [
                    ("Breadth-First Search", searcher.breadth_first_search),
                    ("Depth-First Search", lambda: searcher.depth_first_search(limit=30)),
                    ("Depth-Limited Search (limit=10)", lambda: searcher.depth_limited_search(10)),
                    ("Iterative Deepening Search", searcher.iterative_deepening_search),
                    ("Uniform Cost Search", searcher.uniform_cost_search),
                    ("Bidirectional Search", searcher.bidirectional_search)
                ]
                
                results = []
                for name, strategy in strategies:
                    print(f"\n{name}:")
                    searcher = UninformedSearch(problem)  # Reset searcher
                    solution, stats = strategy()
                    results.append((name, solution is not None, stats))
                    
                    if solution is not None:
                        print(f"  Solution found! Path length: {len(solution)}")
                    else:
                        print(f"  No solution found")
                    print(f"  Time: {stats['time']:.4f}s, Nodes: {stats['nodes_expanded']}")
                
                print("\n" + "="*50)
                print("SUMMARY:")
                for name, found, stats in results:
                    status = "SOLVED" if found else "FAILED"
                    print(f"{name:30} {status:10} Time: {stats['time']:7.4f}s  Nodes: {stats['nodes_expanded']:6d}")
                print("="*50)

if __name__ == "__main__":
    main()