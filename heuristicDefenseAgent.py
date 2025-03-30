import util
from capture import GameState
from captureAgents import CaptureAgent

class HeuristicDefense():
    def __init__(self, agent):
        self.agent = agent

    def evaluateState(self, state: GameState):
        features = self.getFeatures(state)
        weights = self.getWeights(state)
        return features * weights
    
    def getFeatures(self, state):
        features = util.Counter()
        myPos = state.getAgentState(self.agent.index).getPosition()
        myState = state.getAgentState(self.agent.index)

        enemies = [state.getAgentState(i) for i in self.agent.getOpponents(state) if state.getAgentState(i).getPosition() is not None]
        enemyPacmen = [a for a in enemies if a.isPacman and a.getPosition()]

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

        # same as baselineTeam.py, promoting being on defending side
        features['onDefense'] = 1
        if myState.isPacman: features['onDefense'] = 0

        return features

    def getWeights(self, state):
        return {
            'distanceToEnemy' : -100,
            'distanceToTargetFood': -50,             
            'closerToCapsule': 50,
            'numInvaders': -1000,
            'onDefense': 500
        }

class HeuristicDefenseAgent(CaptureAgent):
    def registerInitialState(self, gameState: GameState, evaluator=HeuristicDefense):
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