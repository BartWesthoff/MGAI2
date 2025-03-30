from captureAgents import CaptureAgent
import random, math
import time
# tried to follow the slides from the lecture with this implementation
class MCTSAgent3(CaptureAgent):
    def __init__(self, index, timeForComputing=.35, use_rave=True, use_tuned=True, use_progressive_widening=True):
        from heuristicDefenseAgent import HeuristicDefense
        from heuristicOffenseAgent import HeuristicOffense
        CaptureAgent.__init__(self, index)
        self.timeForComputing = timeForComputing
        # parameter tuning: lowered explorationconstant from 3.0 to 1.5 for better balance
        self.explorationConstant = 1.5  # was 3.0
        # enable mcts enhancements
        self.rave_const = 1.0
        self.use_rave = use_rave
        self.use_tuned = use_tuned
        self.use_progressive_widening = use_progressive_widening
        self.index = index
        self.depthLimit = 8  # simulation depth limit
        # assign offense or defense heuristic based on agent index (even indices offense, odd defense)
        self.heuristic = HeuristicDefense(self) if  self.index in (0,1) else HeuristicOffense(self)

    def registerInitialState(self, gameState):
        """Initialize agent (distance calculator, etc.)"""
        CaptureAgent.registerInitialState(self, gameState)
        # initialize team and opponent index lists for easy reference
        self.team_indices = self.getTeam(gameState)
        self.opponent_indices = self.getOpponents(gameState)
        self.start = gameState.getAgentPosition(self.index)

    def chooseAction(self, gameState):
        return self.MCTSSearch(gameState, self.timeForComputing)
    
    def MCTSSearch(self, gameState, timeForComputing):
        root = Node(gameState, self.index, None, None)
        timeStart = time.time()

        iter = 0
        while time.time() - timeStart < timeForComputing:
            node = self.treePolicy(root)
            reward, rollout_actions = self.defaultPolicy(node)
            self.backUp(node, reward, rollout_actions)
            iter += 1
        
        #print("Iterations: ", iter)
        return self.bestChild(root, 0).action

    
    def expand(self, node):
        action = random.choice(node.untriedActions)
        node.untriedActions.remove(action)
        nextState = node.state.generateSuccessor(node.agentIndex, action)
        nextAgent = (node.agentIndex + 1) % node.state.getNumAgents()
        newNode = Node(nextState, nextAgent, node, action)
        node.children[action] = newNode
        if len(node.untriedActions) == 0:
            node.fullyExpanded = True
        return newNode

    def bestChild(self, node, c):
        bestValue = float('-inf')
        bestNodes = []
        for child in node.children.values():
            # calculate ucb score for child with possible rave and uct-tuned adjustments
            avg_value = child.q / child.n
            if self.use_rave:
                amaf_count = node.amaf_counts.get(child.action, 0)
                amaf_value = node.amaf_values.get(child.action, 0.0)
                rave_avg = amaf_value / amaf_count if amaf_count > 0 else 0.0
                # beta factor for rave (balance between direct average and amaf)
                beta = 0.0
                if amaf_count > 0 or child.n > 0:
                    beta = float(amaf_count) / (child.n + amaf_count + 4 * (self.rave_const ** 2) * child.n * amaf_count)
                combined_value = (1 - beta) * avg_value + beta * rave_avg
            else:
                combined_value = avg_value
            # exploration term
            if self.use_tuned:
                # uct-tuned: use variance for exploration
                mean_sq = (child.sq / child.n) if child.n > 0 else 0.0
                var = mean_sq - (avg_value ** 2)
                if var < 0: var = 0.0
                expl_term = math.sqrt((math.log(node.n) / child.n) * min(0.25, var + math.sqrt(2 * math.log(node.n) / child.n)))
                nodeValue = combined_value + c * expl_term
            else:
                nodeValue = combined_value + c * math.sqrt(2 * math.log(node.n) / child.n)
            if nodeValue > bestValue:
                bestValue = nodeValue
                bestNodes = [child]
            elif nodeValue == bestValue:
                bestNodes.append(child)
        return random.choice(bestNodes)
    
    def treePolicy(self, node):
        while not node.isTerminal():
            if len(node.untriedActions) > 0:
                if not self.use_progressive_widening:
                    return self.expand(node)
                else:
                    allowed = int(math.sqrt(node.n))
                    if allowed < 1:
                        allowed = 1
                    if len(node.children) < allowed:
                        return self.expand(node)
                    else:
                        node = self.bestChild(node, self.explorationConstant)
            else:
                node = self.bestChild(node, self.explorationConstant)
        return node
    
    def defaultPolicy(self, node):
        # simulation: start from node state without deep copy (generatesuccessor will clone state)
        currentState = node.state
        depth = 0
        rollout_actions = []
        while depth < self.depthLimit and not currentState.isOver():  # simulation depth limit
            agentIdx = (currentState.data._agentMoved + 1) % currentState.getNumAgents()
            legalActions = currentState.getLegalActions(agentIdx)
            if len(legalActions) == 0:
                break  # no actions available (shouldn't happen unless game over)
            if agentIdx in self.team_indices:
                if agentIdx == self.index:
                    # our agent: choose action via heuristic evaluation (greedy rollout policy)
                    best_val = float('-inf')
                    best_act = None
                    for a in legalActions:
                        succ = currentState.generateSuccessor(agentIdx, a)
                        val = self.heuristic.evaluateState(succ)
                        if val > best_val:
                            best_val = val
                            best_act = a
                    action = best_act
                    rollout_actions.append(action)
                else:
                    # teammate agent: (could use a heuristic policy as well; using random for now)
                    action = random.choice(legalActions)
            else:
                # opponent agent: random action (opponent model could be used here)
                action = random.choice(legalActions)
            currentState = currentState.generateSuccessor(agentIdx, action)
            depth += 1

        # return the rollout result: heuristic evaluation of final state and actions our agent took
        return self.heuristic.evaluateState(currentState), rollout_actions
    
    def backUp(self, node, reward, rollout_actions=None):
        while node is not None:
            node.n += 1
            node.q += reward
            if hasattr(node, 'sq'):
                node.sq += reward * reward
            # if rave is enabled, update amaf for our agent's moves
            if rollout_actions is not None and self.use_rave and node.agentIndex == self.index:
                for act in set(rollout_actions):
                    if act in node.all_actions:
                        node.amaf_counts[act] = node.amaf_counts.get(act, 0) + 1
                        node.amaf_values[act] = node.amaf_values.get(act, 0.0) + reward
            node = node.parent

class Node:
    def __init__(self, state, agentIndex, parent, action):
        self.state = state
        self.agentIndex = agentIndex
        self.parent = parent
        self.action = action
        self.children = {}
        self.amaf_counts = {}
        self.amaf_values = {}
        self.fullyExpanded = False
        self.n = 0
        self.q = 0.0
        self.sq = 0.0
        # legal actions from this state for this agent
        self.all_actions = list(state.getLegalActions(agentIndex))
        self.untriedActions = list(self.all_actions)

    def isTerminal(self):
        return self.state.isOver()

    def isFullyExpanded(self):
        return self.fullyExpanded
