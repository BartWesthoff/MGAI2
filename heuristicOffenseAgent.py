import util
from capture import GameState
from captureAgents import CaptureAgent
import time

class HeuristicOffense():
    def __init__(self, agent):
        self.agent = agent
    
    def evaluateState(self, state: GameState):
        features = self.getFeatures(state)
        weights = self.getWeights(state)
        return features * weights
    
    # similar to baselineTeam.py but with enemy evasion/dead-end detection and 
    # a mechanism to score when numCarrying > 0. However the since we only look 1 step ahead
    # the agent seems to often just "tries to hide" from enemy agents. Since its greedy
    # ----
    # Works by mainaining wanted and unwanted features and weights for each feature and computing
    # a sum of the product of the features and weights
    def getFeatures(self, gameState):
        features = util.Counter()
        myPos = gameState.getAgentState(self.agent.index).getPosition()
        myState = gameState.getAgentState(self.agent.index)
        foodList = self.agent.getFood(gameState).asList()
        if len(foodList) > 0:
            minFoodDist = min([self.agent.getMazeDistance(myPos, food) for food in foodList])
            features['distanceToFood'] = minFoodDist

        features['successorScore'] = -len(foodList)

        enemies = [gameState.getAgentState(i) for i in self.agent.getOpponents(gameState)]
        enemyDef = [a for a in enemies if not a.isPacman and a.scaredTimer == 0 and a.getPosition() is not None]

        if len(enemyDef) > 0:
            dists = [self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemyDef if a.scaredTimer == 0]
            minEnemyDist = min(dists)
            features['distanceToEnemy'] = min(minEnemyDist,4) # so essentially we only care about changes within 4 distance

        if len(gameState.getLegalActions(self.agent.index)) == 2:
            features['deadEnd'] = 1

        midwidth = gameState.data.layout.width // 2
        if self.agent.red:
            midwidth -= 1

        dist = 99
        for i in range(gameState.data.layout.height):
            if not gameState.hasWall(midwidth, i):
                dist = min(dist, self.agent.getMazeDistance(myPos, (midwidth, i)))

        carrying = myState.numCarrying
        isPacman = myState.isPacman
        homeDist = 0 if not isPacman else dist # only care on the enemy side



        if isPacman and carrying > 0:
            foodFactor = min(carrying / 10, 1.0)  # urgency increases with food carried (peaks at 5)
            distanceFactor = homeDist / 15       # urgency increases with distance (normalized to 15)
            enemyFactor = 0
            if len(enemyDef) > 0:
                enemyFactor = max(0, 1 - (minEnemyDist / 6))  # 0 if enemy >6 units away, 1 if on top

            urgency = (1 * foodFactor) + (0.15 * distanceFactor) + (0.4 * enemyFactor)
            urgency = min(urgency, 1.0)
            features['distanceToOwnSide'] = homeDist * (urgency*6)
        capsule = self.agent.getCapsules(gameState)
        if len(capsule) > 0:
            minCapsuleDist = min([self.agent.getMazeDistance(myPos, cap) for cap in capsule])
            features['distanceToCapsule'] = minCapsuleDist
        else:
            features['distanceToCapsule'] = 0

        return features

    def getWeights(self, gameState):
        weights = {
            'successorScore': 100,
            'distanceToFood': -3,
            'distanceToEnemy': 4,
            'distanceToOwnSide': -1,
            'deadEnd': -2,
            'distanceToCapsule': -3
        }
        return weights
    


class HeuristicOffenseAgent(CaptureAgent):
    def registerInitialState(self, gameState: GameState, evaluator=HeuristicOffense):
        CaptureAgent.registerInitialState(self, gameState)
        self.start = gameState.getAgentPosition(self.index)
        self.evaluator = evaluator(self)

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