# myTeam.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

from heuristicAgent import HeuristicAgent
from mctsAgent import MCTSAgent
from MCTSAgent3 import MCTSAgent3
from captureAgents import CaptureAgent
import random, time, util
from game import Directions
import game
from capture import GameState
import math
#################
# Team creation #
#################

def createTeam(firstIndex, secondIndex, isRed,
               first = 'MCTSAgent3', second = 'MCTSAgent3'):
  """
  This function should return a list of two agents that will form the
  team, initialized using firstIndex and secondIndex as their agent
  index numbers.  isRed is True if the red team is being created, and
  will be False if the blue team is being created.

  As a potentially helpful development aid, this function can take
  additional string-valued keyword arguments ("first" and "second" are
  such arguments in the case of this function), which will come from
  the --redOpts and --blueOpts command-line arguments to capture.py.
  For the nightly contest, however, your team will be created without
  any extra arguments, so you should make sure that the default
  behavior is what you want for the nightly contest.
  """

  # The following line is an example only; feel free to change it.
  return [eval(first)(firstIndex), eval(second)(secondIndex)]

##########
# Agents #
##########


class MCTSAgent(CaptureAgent):
    def registerInitialState(self, gameState: GameState):
        CaptureAgent.registerInitialState(self, gameState)
        self.start = gameState.getAgentPosition(self.index)
        self.maxDepth = 3
        self.iterations = 200
        midWidth = gameState.data.layout.width // 2
        midHeight = gameState.data.layout.height // 2
        offset = -2 if self.red else 2
        self.patrolPoint = (midWidth + offset, midHeight)

    def chooseAction(self, gameState: GameState):
        bestAction = self.mctsDecision(gameState)
        return bestAction if bestAction else random.choice(gameState.getLegalActions(self.index))

    def mctsDecision(self, gameState: GameState):
        actions = gameState.getLegalActions(self.index)
        bestAction = None
        bestScore = float('-inf')

        for action in actions:
            totalReward = 0
            for _ in range(self.iterations):
                totalReward += self.rollout(gameState.generateSuccessor(self.index, action), depth=0)
            avgReward = totalReward / self.iterations

            if avgReward > bestScore:
                bestScore = avgReward
                bestAction = action

        return bestAction

    def rollout(self, state: GameState, depth: int):
        currentState = state
        while depth < self.maxDepth and not currentState.isOver():
            actions = currentState.getLegalActions(self.index)
            action = self.rolloutPolicy(currentState, actions)
            currentState = currentState.generateSuccessor(self.index, action)
            depth += 1
        return self.evaluateState(currentState)

    def rolloutPolicy(self, state, actions):
        return random.choice(actions)

    def evaluateState(self, state: GameState):
        return 0  # Should be overridden by subclasses

class MCTSChaserAgent(MCTSAgent):
    def evaluateState(self, state: GameState):
        enemies = [state.getAgentState(i) for i in self.getOpponents(state)]
        pacmen = [e for e in enemies if e.isPacman and e.getPosition() is not None]
        myPos = state.getAgentPosition(self.index)
        if pacmen:
            return -min(self.getMazeDistance(myPos, pac.getPosition()) for pac in pacmen)
        return -self.getMazeDistance(myPos, self.patrolPoint)

    def rolloutPolicy(self, state: GameState, actions):
        enemies = [state.getAgentState(i) for i in self.getOpponents(state)]
        pacmen = [e for e in enemies if e.isPacman and e.getPosition() is not None]
        if pacmen:
            successorPositions = [(state.generateSuccessor(self.index, action).getAgentPosition(self.index), action) for action in actions]
            bestAction = min(successorPositions, key=lambda x: min(self.getMazeDistance(x[0], pac.getPosition()) for pac in pacmen))[1]
            return bestAction
        successorPositions = [(state.generateSuccessor(self.index, action).getAgentPosition(self.index), action) for action in actions]
        bestAction = min(successorPositions, key=lambda x: self.getMazeDistance(x[0], self.patrolPoint))[1]
        return bestAction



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

        if len(enemyPacmen) > 0:
            dists = [self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemyPacmen]
            enemyLocations = [a.getPosition() for a in enemyPacmen]
        else:
            dists = [self.agent.getMazeDistance(myPos, a.getPosition()) for a in enemies]
            enemyLocations = [a.getPosition() for a in enemies]
        
        targetLocation = min(enemyLocations, key=lambda x: self.agent.getMazeDistance(myPos, x))
        features['distanceToEnemy'] = min(dists)

        # find target food, closest food to target enemy
        # idea here is to move towards the enemy as well as to the food that the enemy is targeting
        # important to note that we are assuming that the enemy is targeting the closest food
        foodList = self.agent.getFood(state).asList()
        if len(foodList) > 0:
            minFoodDist = min([self.agent.getMazeDistance(myPos, food) for food in foodList])
            features['distanceToTargetFood'] = minFoodDist
        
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
            'distanceToEnemy' : -4,
            'distanceToTargetFood': -2,
            'closerToCapsule': 5,
            'numInvaders': -100,
            'onDefense': 50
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
        time.sleep(.1) # TODO REMOVE THIS, added this so I can see what is going on, otherwise the game is too fast
        
        bestScore = float('-inf')
        for action in actions:
            successor = self.getSuccessor(gameState, action)
            score = self.evaluator.evaluateState(successor)
            if score > bestScore:
                bestScore = score
                bestAction = action
        return bestAction

# class MCTSOffenseAgent(CaptureAgent):
#     def registerInitialState(self, gameState: GameState):
#         CaptureAgent.registerInitialState(self, gameState)
#         self.start = gameState.getAgentPosition(self.index)
#         self.maxDepth = None
#         self.iterations = 100
#         self.explorationWeight = 1.0
    
#     def chooseAction(self, gameState):
#         root = MCTSNode(gameState, self.index, None, None)
#         for _ in range(self.iterations):
#             node = self.select(root)

    
#     def select(self, node):
#         pass

#     def simulateOpponents(self, state):
#         return [
#             random.choice(state.getLegalActions(i))
#             for i in self.getOpponents(state)
#         ]

#     def bestChild(self, node):
#         return max(
#             node.children.values(),
#             key=lambda c: c.q / (c.n + 1e-6) + 
#             self.explorationWeight * math.sqrt((2*math.log(node.n)) / (c.n + 1e-6)),
#         )

#     def backpropagate(self, node, reward):
#         while node is not None:
#             node.n += 1
#             node.q += reward
#             node = node.parent

#     # taken from baselineTeam.py
#     def getSuccessor(self, gameState, action):
#         """
#         Finds the next successor which is a grid position (location tuple).
#         """
#         successor = gameState.generateSuccessor(self.index, action)
#         pos = successor.getAgentState(self.index).getPosition()
#         if pos != util.nearestPoint(pos):
#             # Only half a grid position was covered
#             return successor.generateSuccessor(self.index, action)
#         else:
#             return successor
        

# class MCTSNode:
#     def __init__(self, state, agentIndex, parent, action):
#         self.state = state
#         self.agentIndex = agentIndex
#         self.parent = parent
#         self.action = action
#         self.children = []
#         self.visits = 0
#         self.reward = 0
#         self.fullyExpanded = False
    
#     def isTerminal(self):
#         return self.state.isOver()
    
#     def isFullyExpanded(self):
#         return self.fullyExpanded