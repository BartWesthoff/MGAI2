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
        enemyDef = [a for a in enemies if not a.isPacman and a.scaredTimer < 3] # < 3 so it also moves away from soon to be non-scared enemies

        if enemyDef:
            minEnemyDist = min(self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemyDef)
            features['distanceToEnemy'] = min(minEnemyDist, 4)

        if len(gameState.getLegalActions(self.agent.index)) == 2:
            features['deadEnd'] = 1

        midwidth = gameState.data.layout.width // 2
        if self.agent.red:
            midwidth -= 1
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

        # target enemy is closest enemy pacman
        # if there are no enemy pacmen, we just use the closest enemy
        if len(enemyPacmen) > 0:
            dists = [self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemyPacmen]
            enemyLocations = [a.getPosition() for a in enemyPacmen]
        else:
            dists = [self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemies]
            enemyLocations = [a.getPosition() for a in enemies]

        targetLocation = min(enemyLocations, key=lambda x: self.agent.getMazeDistance(myPos, x))
        features['distanceToEnemy'] = min(dists) # should be same as dist to targetLocation

        # find target food, closest food to target enemy
        # idea here is to move towards the enemy as well as to the food that the enemy is targeting
        # important to note that we are assuming that the enemy is targeting the closest food
        foodList = self.agent.getFoodYouAreDefending(state).asList()
        if len(foodList) > 0:
            targetedFood = min(foodList, key=lambda x: self.agent.getMazeDistance(targetLocation, x))
            features['distanceToTargetFood'] = self.agent.getMazeDistance(myPos, targetedFood)
        else:
            features['distanceToTargetFood'] = 0
        
        # measure closeness to enemy capsule for agent and enemy
        enemyCapsules = self.agent.getCapsulesYouAreDefending(state)
        features['distanceToCapsule'] = 1
        if len(enemyCapsules) > 0:
            minCapsuleDist = min([self.agent.getMazeDistance(myPos, cap) for cap in enemyCapsules])
            enemyDistToCapsule = self.agent.getMazeDistance(targetLocation, enemyCapsules[0]) if len(enemyCapsules) > 0 else 0

            # try to stay closer to the capsule than the nearest enemy,
            # we are presuming that there is just 1 enemy here. This might be bad in case there is more than 1 enemy
            features['closerToCapsule'] = 1 if minCapsuleDist < enemyDistToCapsule else 0


        # reducing this means either we ate them or they left our side,
        # either way reducing this is always good
        invaders = [a for a in enemies if a.isPacman and a.getPosition() is not None]
        features['numInvaders'] = len(invaders)

        # we want to be on our own side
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