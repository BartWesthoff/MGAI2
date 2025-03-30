import util
from capture import GameState

class HeuristicEvaluator:
    def __init__(self, agent):
        self.agent = agent

    def evaluateState(self, state: GameState):
        features = self.getFeatures(state)
        weights = self.getWeights(state)
        return features * weights

    def getFeatures(self, state: GameState):
        raise NotImplementedError

    def getWeights(self, state: GameState):
        raise NotImplementedError

class HeuristicOffense(HeuristicEvaluator):
    def getFeatures(self, gameState):
        features = util.Counter()
        myPos = gameState.getAgentState(self.agent.index).getPosition()
        myState = gameState.getAgentState(self.agent.index)

        foodList = self.agent.getFood(gameState).asList()
        if foodList:
            features['distanceToFood'] = min(self.agent.getMazeDistance(myPos, food) for food in foodList)
        features['successorScore'] = -len(foodList)

        enemies = [gameState.getAgentState(i) for i in self.agent.getOpponents(gameState)]
        enemyDef = [a for a in enemies if not a.isPacman and a.scaredTimer == 0 and a.getPosition()]

        if enemyDef:
            minEnemyDist = min(self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemyDef)
            features['distanceToEnemy'] = min(minEnemyDist, 4)

        if len(gameState.getLegalActions(self.agent.index)) == 2:
            features['deadEnd'] = 1

        midwidth = gameState.data.layout.width // 2
        distToMid = min(self.agent.getMazeDistance(myPos, (midwidth, y))
                        for y in range(gameState.data.layout.height)
                        if not gameState.hasWall(midwidth, y))

        if myState.isPacman and myState.numCarrying > 0:
            foodFactor = min(myState.numCarrying / 10, 1.0)
            distanceFactor = distToMid / 15
            enemyFactor = max(0, 1 - (minEnemyDist / 6)) if enemyDef else 0
            urgency = min((1 * foodFactor) + (0.15 * distanceFactor) + (0.4 * enemyFactor), 1.0)
            features['distanceToOwnSide'] = distToMid * (urgency * 6)

        capsuleList = self.agent.getCapsules(gameState)
        features['distanceToCapsule'] = min((self.agent.getMazeDistance(myPos, cap) for cap in capsuleList),
                                            default=0)
        return features

    def getWeights(self, _):
        return {
            'successorScore': 100,
            'distanceToFood': -3,
            'distanceToEnemy': 4,
            'distanceToOwnSide': -1,
            'deadEnd': -2,
            'distanceToCapsule': -3
        }

class HeuristicDefense(HeuristicEvaluator):
    def getFeatures(self, state: GameState):
        features = util.Counter()
        myPos = state.getAgentState(self.agent.index).getPosition()
        myState = state.getAgentState(self.agent.index)

        enemies = [state.getAgentState(i) for i in self.agent.getOpponents(state) if state.getAgentState(i).getPosition()]
        enemyPacmen = [a for a in enemies if a.isPacman]

        target = min(enemyPacmen or enemies, key=lambda a: self.agent.getMazeDistance(myPos, a.getPosition()))
        features['distanceToEnemy'] = self.agent.getMazeDistance(myPos, target.getPosition())

        foodList = self.agent.getFoodYouAreDefending(state).asList()
        if foodList:
            targetFood = min(foodList, key=lambda x: self.agent.getMazeDistance(target.getPosition(), x))
            features['distanceToTargetFood'] = self.agent.getMazeDistance(myPos, targetFood)

        enemyCapsules = self.agent.getCapsulesYouAreDefending(state)
        if enemyCapsules:
            myDist = min(self.agent.getMazeDistance(myPos, cap) for cap in enemyCapsules)
            enemyDist = self.agent.getMazeDistance(target.getPosition(), enemyCapsules[0])
            features['closerToCapsule'] = 1 if myDist < enemyDist else 0
        features['distanceToCapsule'] = 1

        invaders = [a for a in enemies if a.isPacman]
        features['numInvaders'] = len(invaders)
        features['onDefense'] = 0 if myState.isPacman else 1
        return features

    def getWeights(self, _):
        return {
            'distanceToEnemy': -100,
            'distanceToTargetFood': -50,
            'closerToCapsule': 50,
            'numInvaders': -1000,
            'onDefense': 500
        }