from captureAgents import CaptureAgent
import random, math

class MCTSAgent(CaptureAgent):
    """
    A CaptureAgent that uses Monte Carlo Tree Search (MCTS) to choose actions.
    Incorporates UCB1 selection, RAVE updates, and heuristic-guided rollouts.
    """
    def __init__(self, index, timeForComputing=0.1, **kwargs):
        CaptureAgent.__init__(self, index)  # call base initializer
        # hyperparameters for mcts
        self.iterations = kwargs.get('iterations', 100)          # number of mcts simulations per move
        self.rollout_depth = kwargs.get('rolloutDepth', 5)       # number of agent moves (cycles) to simulate in each rollout
        self.exploration_const = kwargs.get('explorationConst', 1.0)  # ucb1 exploration constant (c)
        self.rave_const = kwargs.get('raveConst', 1.0)           # rave beta constant (b in formula)
        # we will use heuristic-guided rollouts by default

    def registerInitialState(self, gameState):
        """Initialize agent (distance calculator, etc.)"""
        CaptureAgent.registerInitialState(self, gameState)
        # record initial position
        self.start = gameState.getAgentPosition(self.index)
        # determine teammates (for simulation decisions)
        self.team_indices = self.getTeam(gameState)
        self.opponent_indices = self.getOpponents(gameState)

    class Node:
        __slots__ = ['state', 'parent', 'parent_action', 'children', 'untried_actions',
                     'visits', 'total_value', 'amaf_counts', 'amaf_values']
        def __init__(self, state, parent=None, parent_action=None, untried_actions=None):
            self.state = state            # gamestate at this node (at agent's turn)
            self.parent = parent
            self.parent_action = parent_action
            self.children = {}           # dict: action -> node
            self.untried_actions = untried_actions[:] if untried_actions is not None else []
            self.visits = 0
            self.total_value = 0.0
            # rave statistics for actions from this node
            self.amaf_counts = {}  # action -> int (times action seen in rollout)
            self.amaf_values = {}  # action -> float (cumulative reward of that action in rollouts)

    def chooseAction(self, gameState):
        """Runs MCTS from the current gameState and returns the selected action."""
        # initialize root node for current state (it is this agent's turn when chooseaction is called)
        legal_actions = gameState.getLegalActions(self.index)
        # (include stop as a legal action; mcts will learn if it's useful or not. usually it's allowed.)
        root = self.Node(gameState, parent=None, parent_action=None, untried_actions=legal_actions)

        # mcts main loop
        for _ in range(self.iterations):
            # selection: traverse tree using ucb1+rave until a node with untried actions or terminal state is reached
            node = root
            # track the sequence of agent actions (our agent's moves) in this simulation for rave updates
            agent_actions_in_playout = []

            # selection phase: descend to a leaf (or expandable) node
            while node.untried_actions == [] and node.children:
                # all actions tried; select child with highest ucb1 + rave value
                best_value = float("-inf")
                best_action = None
                parent_visits = node.visits
                # pre-calc log term
                log_parent = math.log(parent_visits) if parent_visits > 0 else 0.0
                for action, child in node.children.items():
                    # compute average values
                    if child.visits > 0:
                        avg_value = child.total_value / child.visits
                    else:
                        avg_value = 0.0
                    # rave values for this action at current node
                    amaf_count = node.amaf_counts.get(action, 0)
                    amaf_value = node.amaf_values.get(action, 0.0)
                    rave_avg = 0.0
                    if amaf_count > 0:
                        rave_avg = amaf_value / amaf_count
                    # beta calculation for rave (daniel silver's formula)
                    beta = 0.0
                    if child.visits > 0 or amaf_count > 0:
                        beta = amaf_count / float(child.visits + amaf_count + 4 * (self.rave_const ** 2) * child.visits * amaf_count)
                    # combined value
                    combined_value = (1 - beta) * avg_value + beta * rave_avg
                    # ucb1 exploration term
                    ucb = self.exploration_const * math.sqrt(log_parent / (child.visits + 1e-6))
                    score = combined_value + ucb
                    if score > best_value:
                        best_value = score
                        best_action = action
                if best_action is None:
                    break  # no legal actions (should not happen as game not over unless at terminal)
                # move to the selected child
                node = node.children[best_action]
                agent_actions_in_playout.append(best_action)  # record our agent's action in this path

            # expansion: if we have any untried action from this node, expand by one
            if node.untried_actions:
                action = random.choice(node.untried_actions)
                node.untried_actions.remove(action)
                # simulate this one action and opponent responses to get to our next turn state
                next_state = self.simulateEnvironment(node.state, self.index, action)
                # create new child node for the resulting state (if not terminal)
                next_legal = []
                if not next_state.isOver():
                    next_legal = next_state.getLegalActions(self.index)
                child_node = self.Node(next_state, parent=node, parent_action=action, untried_actions=next_legal)
                node.children[action] = child_node
                node = child_node
                agent_actions_in_playout.append(action)

            # simulation: perform a rollout from node.state (which is at our agent's turn) for a limited depth
            rollout_reward = self.rollout(node.state)

            # backpropagation: update stats for all nodes in path (including node) up to root
            curr_node = node
            # collect all unique actions our agent took in this playout (for rave updates)
            # this includes actions in tree path (agent_actions_in_playout) and those in rollout.
            # the rollout function returns a list of our agent's actions taken during the rollout.
            # we'll combine those with agent_actions_in_playout.
            if isinstance(rollout_reward, tuple):
                # if rollout returned (reward, agent_actions_list)
                reward, rollout_agent_actions = rollout_reward
            else:
                reward = rollout_reward
                rollout_agent_actions = []
            # combine agent actions from tree path and rollout
            agent_actions_set = set(agent_actions_in_playout + rollout_agent_actions)

            # propagate reward upwards
            while curr_node is not None:
                curr_node.visits += 1
                curr_node.total_value += reward
                # update rave statistics at this node for all moves our agent made in this playout
                for act in agent_actions_set:
                    if act not in curr_node.amaf_counts:
                        curr_node.amaf_counts[act] = 0
                        curr_node.amaf_values[act] = 0.0
                    curr_node.amaf_counts[act] += 1
                    curr_node.amaf_values[act] += reward
                curr_node = curr_node.parent

        # after simulations, pick the action with the best average value (or highest visit count)
        best_action = None
        best_avg = float("-inf")
        for action, child in root.children.items():
            if child.visits > 0:
                avg_value = child.total_value / child.visits
            else:
                avg_value = float("-inf")
            if avg_value > best_avg:
                best_avg = avg_value
                best_action = action
        if best_action is None:
            best_action = random.choice(legal_actions)
        return best_action

    def simulateEnvironment(self, gameState, agentIndex, action):
        """
        Simulate one full turn of our agent (agentIndex) taking `action`, then all other agents
        (teammate and opponents) taking their actions in order, until it is this agent's turn again.
        Returns the resulting game state after this round of moves.
        """
        state = gameState.generateSuccessor(agentIndex, action)
        # now simulate subsequent agents in turn
        num_agents = len(gameState.getLegalActions(agentIndex))  # not a reliable way to get num agents
        # better: get total agents count from known team/opponent lists
        total_agents = len(self.team_indices) + len(self.opponent_indices)
        # turn order cycles through all agents
        next_index = (agentIndex + 1) % total_agents
        while next_index != agentIndex and not state.isOver():
            # determine action for next agent (teammate or opponent)
            next_actions = state.getLegalActions(next_index)
            if len(next_actions) == 0:
                # no action possible (game might be over)
                break
            if next_index in self.team_indices:
                # teammate (on our team) - use heuristic evaluation to pick best action
                best_val = float("-inf")
                best_act = None
                for a in next_actions:
                    succ = state.generateSuccessor(next_index, a)
                    val = self.evaluateStateForAgent(succ, next_index)
                    if val > best_val:
                        best_val = val
                        best_act = a
                chosen_action = best_act if best_act is not None else random.choice(next_actions)
            else:
                # opponent agent - simulate as rational (maximize their own team perspective, which is opposite of ours)
                best_val = float("-inf")
                best_act = None
                for a in next_actions:
                    succ = state.generateSuccessor(next_index, a)
                    val = self.evaluateStateForAgent(succ, next_index)
                    # opponent will choose action that maximizes their perspective (which is minimizing our perspective)
                    if val > best_val:
                        best_val = val
                        best_act = a
                chosen_action = best_act if best_act is not None else random.choice(next_actions)
            # apply chosen action
            state = state.generateSuccessor(next_index, chosen_action)
            next_index = (next_index + 1) % total_agents
        return state

    def rollout(self, gameState):
        """
        Perform a rollout (simulation) from the given state (assumed to be this agent's turn)
        for a number of cycles (self.rollout_depth). Uses heuristic policy for all agents.
        Returns the cumulative reward (from this agent's perspective) of the final state,
        and also returns the sequence of this agent's actions during the rollout for RAVE.
        """
        state = gameState
        rollout_actions = []  # track our agent's actions during rollout
        total_agents = len(self.team_indices) + len(self.opponent_indices)
        for _ in range(self.rollout_depth):
            if state.isOver():
                break
            # our agent's turn
            our_actions = state.getLegalActions(self.index)
            if len(our_actions) == 0:
                break
            # choose action for our agent via heuristic (or random if no action better)
            best_val = float("-inf")
            best_act = None
            for a in our_actions:
                succ = state.generateSuccessor(self.index, a)
                val = self.evaluateStateForAgent(succ, self.index)
                if val > best_val:
                    best_val = val
                    best_act = a
            if best_act is None:
                best_act = random.choice(our_actions)
            rollout_actions.append(best_act)
            state = state.generateSuccessor(self.index, best_act)
            if state.isOver():
                break
            # simulate the other agents' moves for one full cycle until our turn again
            next_idx = (self.index + 1) % total_agents
            while next_idx != self.index:
                if state.isOver():
                    break
                next_actions = state.getLegalActions(next_idx)
                if len(next_actions) == 0:
                    break
                if next_idx in self.team_indices:
                    # teammate move
                    best_val = float("-inf")
                    best_act = None
                    for a in next_actions:
                        succ = state.generateSuccessor(next_idx, a)
                        val = self.evaluateStateForAgent(succ, next_idx)
                        if val > best_val:
                            best_val = val
                            best_act = a
                    chosen = best_act if best_act is not None else random.choice(next_actions)
                else:
                    # opponent move
                    best_val = float("-inf")
                    best_act = None
                    for a in next_actions:
                        succ = state.generateSuccessor(next_idx, a)
                        val = self.evaluateStateForAgent(succ, next_idx)
                        if val > best_val:
                            best_val = val
                            best_act = a
                    chosen = best_act if best_act is not None else random.choice(next_actions)
                state = state.generateSuccessor(next_idx, chosen)
                next_idx = (next_idx + 1) % total_agents
            # end of one cycle
        # compute reward from final state
        # use heuristic evaluation of final state as rollout reward
        final_value = self.evaluateStateForAgent(state, self.index)
        return (final_value, rollout_actions)

    def evaluateStateForAgent(self, gameState, agentIndex):
        """
        Evaluate the given gameState from the perspective of agentIndex.
        Returns a heuristic value of the state for that agent's team.
        This is similar to HeuristicAgent.evaluateState but generalized for any agent.
        """
        # determine if this agent is on our team or opponent team
        if agentIndex in self.team_indices:
            # same team as mcts agent (our perspective)
            perspective_score = self.getScore(gameState)
            team_indices = self.team_indices
            opp_indices = self.opponent_indices
            agent_is_red = gameState.isOnRedTeam(agentIndex)
        else:
            # opponent team
            # opponent's perspective score is opposite of our score
            perspective_score = -self.getScore(gameState)
            team_indices = self.opponent_indices  # opponent's team indices
            opp_indices = self.team_indices
            agent_is_red = gameState.isOnRedTeam(agentIndex)
        value = perspective_score * 100.0

        agent_state = gameState.getAgentState(agentIndex)
        agent_pos = agent_state.getPosition()
        # lists of food and capsules from perspective of agentindex
        if agent_is_red:
            food_to_eat = gameState.getBlueFood().asList()       # food on opponent (blue) side
            food_to_defend = gameState.getRedFood().asList()     # food on agent's own (red) side
            capsules_to_eat = gameState.getBlueCapsules()
        else:
            food_to_eat = gameState.getRedFood().asList()        # food on opponent (red) side
            food_to_defend = gameState.getBlueFood().asList()    # food on agent's own (blue) side
            capsules_to_eat = gameState.getRedCapsules()
        if agent_state.isPacman:
            # offensive mode
            if len(food_to_eat) > 0:
                min_food_dist = min(self.getMazeDistance(agent_pos, food) for food in food_to_eat)
            else:
                min_food_dist = 0
            value += -4.0 * float(min_food_dist)
            # capsules
            if len(capsules_to_eat) > 0:
                min_capsule_dist = min(self.getMazeDistance(agent_pos, cap) for cap in capsules_to_eat)
            else:
                min_capsule_dist = 0
            if min_capsule_dist > 0:
                value += -2.0 * float(min_capsule_dist)
            # nearest ghost (enemy defender)
            min_ghost_dist = float("inf")
            ghost_scared = False
            for opp in opp_indices:
                opp_state = gameState.getAgentState(opp)
                if not opp_state.isPacman:
                    # opponent is a ghost
                    opp_pos = opp_state.getPosition()
                    d = self.getMazeDistance(agent_pos, opp_pos)
                    if d < min_ghost_dist:
                        min_ghost_dist = d
                        ghost_scared = (opp_state.scaredTimer if hasattr(opp_state, "scaredTimer") else 0) > 0
            if min_ghost_dist == float("inf"):
                min_ghost_dist = None
            if min_ghost_dist is not None and not ghost_scared:
                if min_ghost_dist <= 1:
                    value -= 1000.0  # extremely dangerous to be at or adjacent to ghost
                else:
                    value += -100.0 / float(min_ghost_dist)
            # carrying food, encourage return
            carry_count = 0
            if hasattr(agent_state, "numCarrying"):
                carry_count = agent_state.numCarrying
            if carry_count > 0:
                home_dist = self.getMazeDistance(agent_pos, self.start)  # approximate distance to safety
                value += -2.0 * home_dist * carry_count
        else:
            # defensive mode
            # invaders (enemy pacmen on this agent's side)
            invaders = [opp for opp in opp_indices if gameState.getAgentState(opp).isPacman]
            if len(invaders) > 0:
                min_invader_dist = float("inf")
                invader_carry = 0
                for opp in invaders:
                    opp_state = gameState.getAgentState(opp)
                    d = self.getMazeDistance(agent_pos, opp_state.getPosition())
                    if d < min_invader_dist:
                        min_invader_dist = d
                        if hasattr(opp_state, "numCarrying"):
                            invader_carry = opp_state.numCarrying
                        else:
                            invader_carry = 0
                if hasattr(agent_state, "scaredTimer") and agent_state.scaredTimer > 0:
                    # ghost is scared, want to avoid pacman
                    if min_invader_dist <= 1:
                        value -= 1000.0  # avoid being eaten
                    else:
                        value += 1.0 * float(min_invader_dist)
                else:
                    # chase invader
                    value += -10.0 * float(min_invader_dist) * (1 + invader_carry)
                    if min_invader_dist <= 1:
                        value += 200.0 * (1 + invader_carry)
            else:
                # no invaders: patrol near important food
                if len(food_to_defend) > 0:
                    if agent_is_red:
                        border_x = max([p[0] for p in food_to_defend])
                        target_food = [p for p in food_to_defend if p[0] == border_x]
                    else:
                        border_x = min([p[0] for p in food_to_defend])
                        target_food = [p for p in food_to_defend if p[0] == border_x]
                    # choose the one closest to current position
                    target = None
                    min_dist = float("inf")
                    for p in target_food:
                        d = self.getMazeDistance(agent_pos, p)
                        if d < min_dist:
                            min_dist = d
                            target = p
                    if target is not None and min_dist != float("inf"):
                        value += -1.0 * float(min_dist)
            # if ghost is scared and near pacman, penalize
            # (handled in invader loop above for <=1 case)
        # small penalty for stopping (to encourage movement if possible)
        # only apply if agent has the option to move
        legal = gameState.getLegalActions(agentIndex)
        if legal and 'Stop' in legal:
            value -= 1.0
        return value
