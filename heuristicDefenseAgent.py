import util
from capture import GameState
from captureAgents import CaptureAgent
from heuristics import HeuristicDefense

class HeuristicDefenseAgent(CaptureAgent):
    def registerInitialState(self, gameState: GameState):
        CaptureAgent.registerInitialState(self, gameState)
        self.start = gameState.getAgentPosition(self.index)
        self.evaluator = HeuristicDefense(self)

    # taken from baselineTeam.py
    def getSuccessor(self, gameState, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = gameState.generateSuccessor(self.index, action)
        pos = successor.getAgentState(self.index).getPosition()
        if pos != util.nearestPoint(pos):
            # Only half a grid position was covered
            return successor.generateSuccessor(self.index, action)
        else:
            return successor
        
    def chooseAction(self, gameState):
        actions = gameState.getLegalActions(self.index)
        bestAction = None
        
        bestScore = float('-inf')
        for action in actions:
            successor = self.getSuccessor(gameState, action)
            score = self.evaluator.evaluateState(successor)
            if score > bestScore:
                bestScore = score
                bestAction = action
        return bestAction