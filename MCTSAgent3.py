from captureAgents import CaptureAgent
import random, math
import time
# tried to follow the slides from the lecture with this implementation
class MCTSAgent3(CaptureAgent):
    def __init__(self, index, timeForComputing=.3):
        from myTeam import HeuristicDefense, HeuristicOffense
        CaptureAgent.__init__(self, index)
        self.timeForComputing = timeForComputing
        self.explorationConstant = 3.0
        self.index = index
        self.depthLimit = 8
        self.heuristic = HeuristicDefense(self) if  self.index in (0,1) else HeuristicOffense(self)

    def registerInitialState(self, gameState):
        """Initialize agent (distance calculator, etc.)"""
        CaptureAgent.registerInitialState(self, gameState)
        self.start = gameState.getAgentPosition(self.index)

    def getAction(self, gameState):
        return self.MCTSSearch(gameState, self.timeForComputing)
    
    def MCTSSearch(self, gameState, timeForComputing):
        root = Node(gameState, self.index, None, None)
        timeStart = time.time()

        iter = 0
        while time.time() - timeStart < timeForComputing:
            node = self.treePolicy(root)
            reward = self.defaultPolicy(node)
            self.backUp(node, reward)
            iter += 1
        
        print("Iterations: ", iter)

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
            nodeValue = child.q / child.n + c * math.sqrt(2 * math.log(node.n) / child.n)
            if nodeValue > bestValue:
                bestValue = nodeValue
                bestNodes = [child]
            elif nodeValue == bestValue:
                bestNodes.append(child)
        return random.choice(bestNodes)
    
    def treePolicy(self, node):
        while not node.isTerminal():
            if not node.isFullyExpanded():
                return self.expand(node)
            else:
                node = self.bestChild(node, self.explorationConstant)
        return node
    
    def defaultPolicy(self, node):
        currentState = node.state.deepCopy()
        depth = 0
        while depth < self.depthLimit and not currentState.isOver():
            agentIdx = (currentState.data._agentMoved + 1) % currentState.getNumAgents()
            action = random.choice(currentState.getLegalActions(agentIdx))
            currentState = currentState.generateSuccessor(agentIdx, action)
            depth += 1

        return self.heuristic.evaluateState(currentState)
    
    def backUp(self, node, reward):
        while node is not None:
            node.n += 1
            node.q += reward
            node = node.parent

class Node:
    def __init__(self, state, agentIndex, parent, action):
        self.state = state
        self.agentIndex = agentIndex
        self.parent = parent
        self.action = action
        self.children = {}
        self.fullyExpanded = False
        self.n = 0
        self.q = 0
        self.untriedActions = state.getLegalActions(agentIndex)

    def isTerminal(self):
        return self.state.isOver()

    def isFullyExpanded(self):
        return self.fullyExpanded