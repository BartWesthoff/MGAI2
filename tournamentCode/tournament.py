# RUN THIS FILE FROM SAME DIR AS capture.py

import subprocess
from trueskill import Rating, TrueSkill
import time

env = TrueSkill()

agents = {
    "HeurOff": Rating(),
    "HeurDef": Rating(),
    "BaselineOff": Rating(),
    "BaselineDef": Rating(),
    "MCTSOff": Rating(),
    "MCTSDef": Rating(),
    "MCTSOffNOPT": Rating(),
    "MCTSDefNOPT": Rating(),
    "MCTSChaser": Rating(),
}


teams = [
    {"name": "baselineTeam", "agents": ["BaselineOff", "BaselineDef"]},
    {"name": "tournamentCode/teams/teamHeur", "agents": ["HeurOff", "HeurDef"]},
    {"name": "tournamentCode/teams/teamMCTSOPT", "agents": ["MCTSOff", "MCTSDef"]},
    {"name": "tournamentCode/teams/teamMCTSNOPT", "agents": ["MCTSOffNOPT", "MCTSDefNOPT"]},
    {"name": "tournamentCode/teams/teamMixed1", "agents": ["HeurDef", "MCTSOff"]},
    {"name": "tournamentCode/teams/teamMixed2", "agents": ["MCTSDef", "HeurOff"]},
    {"name": "tournamentCode/teams/teamMixed3", "agents": ["MCTSChaser", "HeurOff"]},
]


def run_match(team1, team2, num_games=1):

    match_results = []
    for i in range(num_games):
        print(f"Match started at {time.strftime('%X')}")
        result = subprocess.run(
            ['python3', 'capture.py', '-r', team1['name'], '-b', team2['name'], '-q'],
            capture_output=True,
            text=True
        )
        print(result.stdout)
        print(result.stderr)
            
        try:
            with open('score', 'r') as f:
                scores = [int(line.strip()) for line in f]
        except FileNotFoundError:
            print("Error: Score file not found!")
            return
        
        for score in scores:
            if score == 0:
                match_results.append((0, 0))  # draw
            elif score < 0:
                match_results.append((1, 0))  # Team2 wins
            else:
                match_results.append((1, 0))  # Team1 wins

    print(f"Match results: {match_results}")
    for ranks in match_results:
        team1Agents = team1['agents']
        team2Agents = team2['agents']
        team1Rating = [agents[agent] for agent in team1Agents]
        team2Rating = [agents[agent] for agent in team2Agents]

        (r1_0, r2_0) = env.rate([team1Rating, team2Rating], ranks=list(ranks))

        for agent, new_rating in zip(team1Agents, r1_0):
            agents[agent] = new_rating
        for agent, new_rating in zip(team2Agents, r2_0):
            agents[agent] = new_rating
    
    print(f"Series ended at {time.strftime('%X')}")


matches = [
    (teams[0], teams[1]),
    (teams[0], teams[2]),
    (teams[0], teams[3]),
    (teams[0], teams[4]),
    (teams[0], teams[5]),
    (teams[0], teams[6]),
    (teams[1], teams[2]),
    (teams[1], teams[3]),
    (teams[1], teams[4]),
    (teams[1], teams[5]),
    (teams[1], teams[6]),
    (teams[2], teams[3]),
    (teams[2], teams[4]),
    (teams[2], teams[5]),
    (teams[2], teams[6]),
    (teams[3], teams[4]),
    (teams[3], teams[5]),
    (teams[3], teams[6]),
    (teams[4], teams[5]),
    (teams[4], teams[6]),
    (teams[5], teams[6]),
]


if __name__ == '__main__':
    for team1, team2 in matches:
        print(f"Running match between {team1['name']} and {team2['name']}")
        run_match(team1, team2, 3)
        
        print(f"Intermediate ratings:")
        for agent, rating in agents.items():
            print(f"{agent}: mu={rating.mu:.2f}, sigma={rating.sigma:.2f}")
        print("--------------------------------------------------")



    print("Final ratings:")
    for agent, rating in agents.items():
        print(f"{agent}: mu={rating.mu:.2f}, sigma={rating.sigma:.2f}")
    
    # write the final ratings to a file
    with open('final_ratings.txt', 'w') as f:
        for agent, rating in agents.items():
            f.write(f"{agent}: mu={rating.mu:.2f}, sigma={rating.sigma:.2f}\n")
