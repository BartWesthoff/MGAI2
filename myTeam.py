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
from heuristics import HeuristicOffense, HeuristicDefense
import random, math, time
import math
#################
# Team creation #
#################

def createTeam(firstIndex, secondIndex, isRed,
               first = 'MCTSChaserAgent3', second = 'MCTSAgent3Offense'):
  return [eval(first)(firstIndex), eval(second)(secondIndex)]

##########
# Agents #
##########
class MCTSAgent3Base(CaptureAgent):
    def __init__(self, index, timeForComputing=0.35, use_rave=True, use_tuned=True, use_progressive_widening=True):
        super().__init__(index)
        self.index = index
        self.timeForComputing = timeForComputing
        self.explorationConstant = 1.5
        self.rave_const = 1.0
        self.use_rave = use_rave
        self.use_tuned = use_tuned
        self.use_progressive_widening = use_progressive_widening
        self.depthLimit = 8
        self.heuristic = None  # To be defined in subclasses

    def registerInitialState(self, gameState):
        super().registerInitialState(gameState)
        self.team_indices = self.getTeam(gameState)
        self.opponent_indices = self.getOpponents(gameState)
        self.start = gameState.getAgentPosition(self.index)

    def chooseAction(self, gameState):
        root = Node(gameState, self.index, None, None)
        timeStart = time.time()
        iterations = 0

        while time.time() - timeStart < self.timeForComputing:
            node = self.treePolicy(root)
            reward, rollout_actions = self.defaultPolicy(node)
            self.backUp(node, reward, rollout_actions)
            iterations += 1

        #print(f"MCTS Iterations for agent {self.index}:", iterations)
        return self.bestChild(root, 0).action

    def treePolicy(self, node):
        while not node.isTerminal():
            if node.untriedActions:
                if not self.use_progressive_widening:
                    return self.expand(node)
                allowed = max(1, int(math.sqrt(node.n)))
                if len(node.children) < allowed:
                    return self.expand(node)
            node = self.bestChild(node, self.explorationConstant)
        return node

    def expand(self, node):
        action = random.choice(node.untriedActions)
        node.untriedActions.remove(action)
        nextState = node.state.generateSuccessor(node.agentIndex, action)
        nextAgent = (node.agentIndex + 1) % node.state.getNumAgents()
        child = Node(nextState, nextAgent, node, action)
        node.children[action] = child
        node.fullyExpanded = not node.untriedActions
        return child

    def bestChild(self, node, c):
        bestValue = float('-inf')
        bestNodes = []

        for child in node.children.values():
            avg = child.q / child.n
            combined = avg

            if self.use_rave:
                amaf_n = node.amaf_counts.get(child.action, 0)
                amaf_q = node.amaf_values.get(child.action, 0.0)
                rave_avg = amaf_q / amaf_n if amaf_n else 0.0
                beta = amaf_n / (child.n + amaf_n + 4 * self.rave_const ** 2 * child.n * amaf_n) if amaf_n or child.n else 0
                combined = (1 - beta) * avg + beta * rave_avg

            if self.use_tuned and child.n > 0:
                var = max(0.0, (child.sq / child.n) - avg ** 2)
                expl = math.sqrt((math.log(node.n) / child.n) * min(0.25, var + math.sqrt(2 * math.log(node.n) / child.n)))
            else:
                expl = math.sqrt(2 * math.log(node.n) / child.n)

            value = combined + c * expl
            if value > bestValue:
                bestValue = value
                bestNodes = [child]
            elif value == bestValue:
                bestNodes.append(child)

        return random.choice(bestNodes)

    def defaultPolicy(self, node):
        state = node.state
        depth = 0
        actions_used = []

        while depth < self.depthLimit and not state.isOver():
            agentIdx = (state.data._agentMoved + 1) % state.getNumAgents()
            legalActions = state.getLegalActions(agentIdx)
            if not legalActions:
                break

            if agentIdx == self.index:
                best_val, best_act = float('-inf'), None
                for action in legalActions:
                    succ = state.generateSuccessor(agentIdx, action)
                    val = self.heuristic.evaluateState(succ)
                    if val > best_val:
                        best_val, best_act = val, action
                action = best_act
                actions_used.append(action)
            else:
                action = random.choice(legalActions)

            state = state.generateSuccessor(agentIdx, action)
            depth += 1

        return self.heuristic.evaluateState(state), actions_used

    def backUp(self, node, reward, rollout_actions):
        while node:
            node.n += 1
            node.q += reward
            node.sq += reward ** 2
            if self.use_rave and node.agentIndex == self.index and rollout_actions:
                for action in set(rollout_actions):
                    if action in node.all_actions:
                        node.amaf_counts[action] = node.amaf_counts.get(action, 0) + 1
                        node.amaf_values[action] = node.amaf_values.get(action, 0.0) + reward
            node = node.parent


class MCTSAgent3Offense(MCTSAgent3Base):
    def registerInitialState(self, gameState):
        super().registerInitialState(gameState)
        self.heuristic = HeuristicOffense(self)


class MCTSAgent3Defense(MCTSAgent3Base):
    def registerInitialState(self, gameState):
        super().registerInitialState(gameState)
        self.heuristic = HeuristicDefense(self)


class Node:
    def __init__(self, state, agentIndex, parent, action):
        self.state = state
        self.agentIndex = agentIndex
        self.parent = parent
        self.action = action
        self.children = {}
        self.n = 0
        self.q = 0.0
        self.sq = 0.0
        self.all_actions = list(state.getLegalActions(agentIndex))
        self.untriedActions = self.all_actions[:]
        self.amaf_counts = {}
        self.amaf_values = {}
        self.fullyExpanded = False

    def isTerminal(self):
        return self.state.isOver()

class HeuristicChase:
    def __init__(self, agent):
        self.agent = agent
        self.patrolPoint = None  # will be set during registerInitialState

    def evaluateState(self, state):
        enemies = [state.getAgentState(i) for i in self.agent.getOpponents(state)]
        pacmen = [e for e in enemies if e.isPacman and e.getPosition() is not None]
        myPos = state.getAgentPosition(self.agent.index)
        if pacmen:
            return -min(self.agent.getMazeDistance(myPos, pac.getPosition()) for pac in pacmen)
        return -self.agent.getMazeDistance(myPos, self.patrolPoint)


class MCTSChaserAgent3(MCTSAgent3Base):
    def registerInitialState(self, gameState):
        super().registerInitialState(gameState)

        # Set patrol point for fallback behavior
        midWidth = gameState.data.layout.width // 2
        midHeight = gameState.data.layout.height // 2
        offset = -2 if self.red else 2
        self.patrolPoint = (midWidth + offset, midHeight)

        # Use a custom chase heuristic
        self.heuristic = HeuristicChase(self)
        self.heuristic.patrolPoint = self.patrolPoint

    def defaultPolicy(self, node):
        state = node.state
        depth = 0
        actions_used = []

        while depth < self.depthLimit and not state.isOver():
            agentIdx = (state.data._agentMoved + 1) % state.getNumAgents()
            legalActions = state.getLegalActions(agentIdx)
            if not legalActions:
                break

            if agentIdx == self.index:
                action = self.chaseRolloutPolicy(state, legalActions)
                actions_used.append(action)
            else:
                action = random.choice(legalActions)

            state = state.generateSuccessor(agentIdx, action)
            depth += 1

        return self.heuristic.evaluateState(state), actions_used

    def chaseRolloutPolicy(self, state, actions):
        enemies = [state.getAgentState(i) for i in self.getOpponents(state)]
        pacmen = [e for e in enemies if e.isPacman and e.getPosition() is not None]

        successorPositions = [
            (state.generateSuccessor(self.index, action).getAgentPosition(self.index), action)
            for action in actions
        ]
        if pacmen:
            return min(
                successorPositions,
                key=lambda x: min(self.getMazeDistance(x[0], p.getPosition()) for p in pacmen)
            )[1]
        return min(successorPositions, key=lambda x: self.getMazeDistance(x[0], self.patrolPoint))[1]