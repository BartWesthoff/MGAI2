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
               first = 'MCTSChaserAgent', second = 'MCTSChaserAgent'):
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