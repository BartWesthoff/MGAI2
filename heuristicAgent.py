from captureAgents import CaptureAgent
import random

class HeuristicAgent(CaptureAgent):
    """
    A CaptureAgent that uses a heuristic evaluation function for state scoring.
    Chooses actions by simulating the successor state and picking the highest evaluated score.
    """

    def registerInitialState(self, gameState):
        """Initialize agent (distance calculator, etc.)"""
        CaptureAgent.registerInitialState(self, gameState)
        # store initial position (spawn) for reference (useful for detecting respawn events)
        self.start = gameState.getAgentPosition(self.index)

    def chooseAction(self, gameState):
        """
        Picks the best action according to the heuristic state evaluation.
        """
        actions = gameState.getLegalActions(self.index)
        # avoid stopping if possible by giving it a slight negative preference
        actions = [a for a in actions]  # include stop for evaluation but it will likely be suboptimal
        best_value = float("-inf")
        best_actions = []
        # evaluate each action's resulting state
        current_state = gameState
        current_agent_state = current_state.getAgentState(self.index)
        current_carry = 0
        if hasattr(current_agent_state, "numCarrying"):
            current_carry = current_agent_state.numCarrying
        current_score = self.getScore(current_state)
        for action in actions:
            successor = current_state.generateSuccessor(self.index, action)
            # heuristic evaluation of the successor state
            value = self.evaluateState(successor)
            # add immediate rewards/penalties for one-step events:
            succ_agent_state = successor.getAgentState(self.index)
            # pellet eaten reward: if carrying increased
            new_carry = 0
            if hasattr(succ_agent_state, "numCarrying"):
                new_carry = succ_agent_state.numCarrying
            if new_carry > current_carry:
                # pacman picked up a food pellet
                value += 30.0  # reward for eating a food pellet
            # capsule eaten reward:
            # check if a capsule was consumed by this action
            # (compare capsules count in opponent territory before vs after)
            prev_caps = []
            next_caps = []
            if self.red:
                prev_caps = current_state.getBlueCapsules()
                next_caps = successor.getBlueCapsules()
            else:
                prev_caps = current_state.getRedCapsules()
                next_caps = successor.getRedCapsules()
            if len(next_caps) < len(prev_caps):
                value += 100.0  # reward for eating a power capsule
            # deposit food reward: if score increased (food returned to home)
            score_diff = self.getScore(successor) - current_score
            if score_diff > 0:
                # pacman returned food to home
                value += 100.0 * score_diff  # large reward for scoring points
            # pacman death penalty: if carrying reset to 0 without scoring (dropped food)
            if current_carry > 0 and new_carry == 0 and score_diff == 0:
                # our pacman died and dropped carried food
                value -= 100.0 * current_carry  # penalty for losing food
            # choose best action
            if value > best_value:
                best_value = value
                best_actions = [action]
            elif value == best_value:
                best_actions.append(action)
        # break ties randomly among best actions
        if len(best_actions) == 0:
            return random.choice(actions)
        return random.choice(best_actions)

    def evaluateState(self, gameState):
        """
        Heuristic state evaluation function. Returns a numeric score for the given game state
        from this agent's perspective.
        Considers factors such as food distance, capsules, ghost distance, being eaten or scoring.
        """
        # base score from actual score difference (team points) – heavily weighted
        score = self.getScore(gameState)
        value = score * 100.0

        my_state = gameState.getAgentState(self.index)
        my_pos = my_state.getPosition()
        # determine opponent indices and team indices
        opponents = self.getOpponents(gameState)  # list of enemy indices
        # features for offensive (pacman) mode
        if my_state.isPacman:
            # distance to nearest food pellet (to eat)
            food_list = self.getFood(gameState).asList()
            if len(food_list) > 0:
                min_food_dist = min(self.getMazeDistance(my_pos, food) for food in food_list)
            else:
                min_food_dist = 0
            value += -4.0 * float(min_food_dist)  # closer to food is better (negative distance)

            # distance to nearest capsule (power pellet)
            capsules = []
            if self.red:
                capsules = gameState.getBlueCapsules()
            else:
                capsules = gameState.getRedCapsules()
            if len(capsules) > 0:
                min_capsule_dist = min(self.getMazeDistance(my_pos, cap) for cap in capsules)
            else:
                min_capsule_dist = 0
            # if a ghost threat is near, weight capsules higher, otherwise smaller weight
            if min_capsule_dist > 0:
                value += -2.0 * float(min_capsule_dist)

            # distance to nearest enemy ghost (not scared)
            ghost_dist = None
            ghost_scared = False
            min_ghost_dist = float("inf")
            for opp in opponents:
                opp_state = gameState.getAgentState(opp)
                # consider opponents that are in their own territory (ghosts relative to us)
                if not opp_state.isPacman:
                    # opponent is a ghost
                    dist = self.getMazeDistance(my_pos, opp_state.getPosition())
                    if dist < min_ghost_dist:
                        min_ghost_dist = dist
                        ghost_scared = (opp_state.scaredTimer if hasattr(opp_state, "scaredTimer") else 0) > 0
            if min_ghost_dist == float("inf"):
                min_ghost_dist = None
            # if a non-scared ghost is very close, huge penalty (to avoid being caught)
            if min_ghost_dist is not None and not ghost_scared:
                if min_ghost_dist <= 1:
                    value -= 1000.0  # being adjacent or at same position as active ghost is fatal
                else:
                    # smaller penalty for ghosts within a moderate range
                    value += -100.0 / float(min_ghost_dist)
            # if ghosts are scared, they pose no threat (could even be an opportunity, but we ignore bonus for eating ghosts)
            # encourage returning home if carrying food
            carry_count = 0
            if hasattr(my_state, "numCarrying"):
                carry_count = my_state.numCarrying
            if carry_count > 0:
                # penalty for being far from home when carrying food (to encourage return)
                # distance to nearest boundary (home territory)
                # compute a border position (any point on our side) closest to current position
                # we approximate by distance to start (our spawn) as a heuristic for distance to safe zone
                home_dist = self.getMazeDistance(my_pos, self.start)
                value += -2.0 * home_dist * carry_count

        # features for defensive (ghost) mode
        else:
            # if any opponent pacman (invader) is on our side, chase the closest
            invaders = [opp for opp in opponents if gameState.getAgentState(opp).isPacman]
            if len(invaders) > 0:
                # compute distance to the closest invader
                min_invader_dist = float("inf")
                invader_carry = 0
                for opp in invaders:
                    inv_pos = gameState.getAgentState(opp).getPosition()
                    dist = self.getMazeDistance(my_pos, inv_pos)
                    if dist < min_invader_dist:
                        min_invader_dist = dist
                        # track how much food this invader carries (to prioritize targets)
                        if hasattr(gameState.getAgentState(opp), "numCarrying"):
                            invader_carry = gameState.getAgentState(opp).numCarrying
                        else:
                            invader_carry = 0
                # if we are not scared, getting closer is good
                if hasattr(my_state, "scaredTimer") and my_state.scaredTimer > 0:
                    # if scared, far from invader is better (avoid being eaten)
                    if min_invader_dist <= 1:
                        value -= 1000.0  # being adjacent to powered-up pacman is very dangerous
                    else:
                        value += 1.0 * float(min_invader_dist)
                else:
                    # not scared: chase invader
                    value += -10.0 * float(min_invader_dist) * (1 + invader_carry)
                    if min_invader_dist <= 1:
                        # if on the invader, that means we've caught it
                        value += 200.0 * (1 + invader_carry)  # reward for catching an invader, scaled by food they carried
            else:
                # no invaders visible on our side: position yourself near important areas (defend food or border)
                # target a defensive position (e.g., food closest to the border) to patrol
                defend_food = self.getFoodYouAreDefending(gameState).asList()
                if len(defend_food) > 0:
                    # determine the food pellet closest to the center (likely target for enemy)
                    # for red team, choose food with max x coordinate; for blue, min x coordinate
                    if self.red:
                        border_x = max([p[0] for p in defend_food])
                        # filter to food at that border column
                        candidates = [p for p in defend_food if p[0] == border_x]
                    else:
                        border_x = min([p[0] for p in defend_food])
                        candidates = [p for p in defend_food if p[0] == border_x]
                    # if multiple candidates, choose one closest (in maze distance) to current position
                    target = None
                    min_dist = float("inf")
                    for p in candidates:
                        dist = self.getMazeDistance(my_pos, p)
                        if dist < min_dist:
                            min_dist = dist
                            target = p
                    if target is not None:
                        value += -1.0 * float(min_dist)  # small penalty for distance to target (closer is better)
            # also small penalty for staying idle to encourage movement/patrolling
            # (but do not overly penalize stop if it's occasionally useful)
        if gameState.getLegalActions(self.index) and 'Stop' in gameState.getLegalActions(self.index):
            value -= 1.0
        return value
