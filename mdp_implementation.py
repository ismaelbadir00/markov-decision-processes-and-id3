from copy import deepcopy
import numpy as np
from termcolor import colored
import copy

def getNextStates(mdp, i, j):
    states_list = []
    for a in mdp.actions.keys():
        states_list.append(mdp.step((i, j), a))
    return states_list

def my_round(x, decimals=0):
    factor = 10 ** decimals
    return np.floor(x * factor) / factor

def _compute_state_max_utility(mdp, U, r, c):
    reward = float(mdp.board[r][c])
    next_states = getNextStates(mdp, r, c)
    best = float('-inf')
    for probs in mdp.transition_function.values():
        expected = sum(
            p * (U[nr][nc] if (nr, nc) not in mdp.terminal_states else float(mdp.board[nr][nc]))
            for (nr, nc), p in zip(next_states, probs)
        )
        val = reward + mdp.gamma * expected
        if val > best:
            best = val
    return best

def _should_stop(delta, gamma, epsilon):
    return delta < epsilon * (1 - gamma) / gamma

def _update_cell_utility(mdp, U, r, c):
    """
    Return the new utility for (r,c), handling walls and terminals.
    """
    if mdp.board[r][c] == 'WALL':
        return None
    if (r, c) in mdp.terminal_states:
        return float(mdp.board[r][c])
    return _compute_state_max_utility(mdp, U, r, c)

def _run_value_iteration_once(mdp, U):
    """
    Perform one full sweep over the grid, returning (U_new, delta).
    """
    U_new = deepcopy(U)
    delta = 0.0

    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            new_u = _update_cell_utility(mdp, U, r, c)
            U_new[r][c] = new_u
            # Only compare delta for non‐None cells
            if new_u is not None:
                delta = max(delta, abs(new_u - U[r][c]))
    return U_new, delta

def value_iteration(mdp, U_init, epsilon=10**(-3), max_iters=1000):
    """
    Perform value iteration until utilities converge below threshold.
    Returns utility grid.
    """
    Utility = deepcopy(U_init)
    for _ in range(max_iters):
        U_new, delta = _run_value_iteration_once(mdp, Utility)
        Utility = U_new
        if _should_stop(delta, mdp.gamma, epsilon):
            break
    return Utility
# --- Helpers for get_policy ---

def _expected_utility(mdp, U, r, c, action):
    next_states = getNextStates(mdp, r, c)
    probs = mdp.transition_function[action]
    return sum(p * (U[nr][nc]
                   if (nr, nc) not in mdp.terminal_states else float(mdp.board[nr][nc]))
               for (nr, nc), p in zip(next_states, probs))

def _select_best_action(mdp, U, r, c):
    best_action = None
    best_value = float('-inf')
    for action in mdp.actions:
        val = _expected_utility(mdp, U, r, c, action)
        if val > best_value:
            best_value = val
            best_action = action
    return best_action

def get_policy(mdp, U):
    """
    Derive a deterministic policy by selecting the action
    with highest expected utility in each state.
    """
    policy = [[None for _ in range(mdp.num_col)]
              for _ in range(mdp.num_row)]
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            if mdp.board[r][c] == 'WALL' or (r, c) in mdp.terminal_states:
                policy[r][c] = None
            else:
                policy[r][c] = _select_best_action(mdp, U, r, c)
    return policy

def _get_state_list(mdp):
    states = []
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            if mdp.board[r][c] != 'WALL':
                states.append((r, c))
    return states

def _build_reward_vector(mdp, states):
    rewards = [float(mdp.board[r][c]) for r, c in states]
    return np.array(rewards).reshape(-1, 1)

def _build_transition_matrix(mdp, policy, states):
    n = len(states)
    P = np.zeros((n, n))
    for i, (r, c) in enumerate(states):
        action = policy[r][c]
        if (r, c) in mdp.terminal_states:
            continue
        next_states = getNextStates(mdp, r, c)
        probs = mdp.transition_function[action]
        for (nr, nc), p in zip(next_states, probs):
            j = states.index((nr, nc))
            P[i, j] += p
    return P


def _solve_utilities(P, R, gamma):
    I = np.eye(P.shape[0])
    return np.linalg.inv(I - gamma * P).dot(R)


def _map_utilities_to_grid(mdp, states, utilities):
    U_grid = [[0]*mdp.num_col for _ in range(mdp.num_row)]
    for (r, c), val in zip(states, utilities.flatten()):
        U_grid[r][c] = val
    return U_grid


def policy_evaluation(mdp, policy):
    states = _get_state_list(mdp)
    R = _build_reward_vector(mdp, states)
    P = _build_transition_matrix(mdp, policy, states)
    U_vals = _solve_utilities(P, R, mdp.gamma)
    return _map_utilities_to_grid(mdp, states, U_vals)

def _policies_equal(p1, p2):
    """Check if two policies are identical."""
    return all(p1[i][j] == p2[i][j] for i in range(len(p1)) for j in range(len(p1[0])))


def _clear_invalid_states(policy, mdp):
    """Null out terminal and wall states in a policy grid."""
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            if (r, c) in mdp.terminal_states or mdp.board[r][c] == 'WALL':
                policy[r][c] = None


def policy_iteration(mdp, policy_init):
    """
    Perform policy iteration until convergence.
    Returns the optimal policy grid.
    """
    policy = deepcopy(policy_init)
    while True:
        # evaluation
        utility = policy_evaluation(mdp, policy)
        # improvement
        new_policy = get_policy(mdp, utility)
        # convergence check
        if _policies_equal(policy, new_policy):
            break
        policy = new_policy
    # clean up invalid entries
    _clear_invalid_states(policy, mdp)
    return policy

# Helper: compute expected utility sums for each action at state (i, j)
def _compute_action_sums(mdp, U, i, j):
    next_states = getNextStates(mdp, i, j)
    sums_list = []
    actions = []
    for action, probs in mdp.transition_function.items():
        curr_sum = float(mdp.board[i][j])
        for (ni, nj), p in zip(next_states, probs):
            curr_sum += p * U[ni][nj]
        sums_list.append(curr_sum)
        actions.append(action)
    return sums_list, actions

# Helper: select all actions within epsilon from max
def _select_max_actions(sums_list, actions, epsilon):
    rounded_digits = len(str(int(1/epsilon))) + 1
    max_sum = max(sums_list)
    max_actions = []
    for value, action in zip(sums_list, actions):
        if abs(round(max_sum, rounded_digits) - round(value, rounded_digits)) < epsilon:
            max_actions.append(action)
    return max_actions

# Helper: collapse action lists to single string initial letters and count multiplicity
def _collapse_and_count(policy, mdp):
    multiplier = 1
    for i in range(mdp.num_row):
        for j in range(mdp.num_col):
            cell = policy[i][j]
            if isinstance(cell, list) and cell and (i, j) not in mdp.terminal_states:
                multiplier *= len(cell)
                # collapse to initials
                policy[i][j] = ''.join(a[0] for a in cell)
    return multiplier

# Helper: format the policy grid as colored table string
def _format_policy_output(policy, mdp):
    rows = []
    for r in range(mdp.num_row):
        row_str = "|"
        for c in range(mdp.num_col):
            if mdp.board[r][c] == 'WALL' or (r, c) in mdp.terminal_states:
                val = mdp.board[r][c]
            else:
                val = str(policy[r][c])
            cell = val[:5].ljust(5)
            if (r, c) in mdp.terminal_states:
                row_str += f" {colored(cell, 'red')} |"
            elif mdp.board[r][c] == 'WALL':
                row_str += f" {colored(cell, 'blue')} |"
            else:
                row_str += f" {cell} |"
        rows.append(row_str)
    return "\n".join(rows) + "\n"

# Main function retained
def get_all_policies(mdp, U, epsilon=10**(-3)):
    # initialize policy grid copy of U
    policy = deepcopy(U)

    # compute best actions per state
    for i in range(mdp.num_row):
        for j in range(mdp.num_col):
            if (i, j) in mdp.terminal_states or mdp.board[i][j] == 'WALL':
                continue
            sums_list, actions = _compute_action_sums(mdp, U, i, j)
            best = _select_max_actions(sums_list, actions, epsilon)
            policy[i][j] = best

    # collapse lists and track count
    _collapse_and_count(policy, mdp)

    # render formatted output
    result = _format_policy_output(policy, mdp)
    return result



def fill_borad_with_reward(mdp,reward):
    for i in range(mdp.num_row):
        for j in range(mdp.num_col):
            if (i,j) in mdp.terminal_states or mdp.board[i][j]== 'WALL':
                continue
            mdp.board[i][j] = f'{reward}'

# --- Helpers for get_policy_for_different_rewards ---
def _initialize_utilities(mdp):
    return [[0 for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]


def _generate_rewards(start=-5.0, end=5.0, step=0.01):
    return np.arange(start, end + step/2, step)


def _format_reward(val):
    return f"{val:.3f}"[:5].ljust(5)


def _print_interval_header(prev, curr):
    # don’t print anything if prev is 0
    if prev == 0:
        return

    high = _format_reward(curr)
    # if prev is –5, only print the upper bound
    if prev == -5:
        print(f"R(s) < {high}")
    else:
        low = _format_reward(prev)
        print(f"{low} < R(s) < {high}")


def _print_final_interval(prev):
    # don’t print anything if prev is 0
    if prev == 0:
        return

    p = _format_reward(prev)
    # if prev is –5, only print the lower bound
    if prev == -5:
        print(f"R(s) < {p}")
    else:
        print(f"R(s) > {p}")

def _initialize_policy(mdp, U, epsilon):
    previous_reward = 0
    fill_borad_with_reward(mdp, previous_reward)
    U = value_iteration(mdp, U)
    previous_policy = get_all_policies(mdp, U, epsilon)
    return previous_reward, previous_policy, U


def _evaluate_reward_step(mdp, reward, U, previous_policy, epsilon):
    fill_borad_with_reward(mdp, reward)
    U = value_iteration(mdp, U)
    current_policy = get_all_policies(mdp, U, epsilon)
    changed = current_policy != previous_policy
    return changed, current_policy, U


def _report_change(previous_reward, reward, previous_policy):
    # only skip everything if the left‐bound is 0
    if previous_reward == 0:
        return

    _print_interval_header(previous_reward, reward)
    # always print the R/U policy grid, even when previous_reward == -5
    print(previous_policy)



def _report_final(previous_reward, previous_policy):
    _print_final_interval(previous_reward)
    print(previous_policy)


def _process_reward_loop(mdp, U, epsilon):
    previous_reward, previous_policy, U = _initialize_policy(mdp, U, epsilon)
    change_points = []

    # 2. Main loop
    for reward in _generate_rewards():
        changed, current_policy, U = _evaluate_reward_step(
            mdp, reward, U, previous_policy, epsilon
        )
        if changed:
            change_points.append(float(round(reward, 3)))
            _report_change(previous_reward, reward, previous_policy)
            previous_policy = current_policy
            previous_reward = reward

    # 3. Final reporting
    _report_final(previous_reward, previous_policy)
    return change_points
def get_policy_for_different_rewards(mdp, epsilon=10**(-3)):
    # 1. Run the scan (prints all the intermediate headers + tables)
    U0 = _initialize_utilities(mdp)
    change_points = _process_reward_loop(mdp, U0, epsilon)

    # 2. Filter out the sentinel -5.0
    change_points = [cp for cp in change_points if cp != -5.0]

    # 3. Print the final policy grid + R(s) > last BEFORE the list
    if change_points:
        last_r = change_points[-1]

        # recompute U and policy at that reward
        U_last = _initialize_utilities(mdp)
        fill_borad_with_reward(mdp, last_r)
        U_last = value_iteration(mdp, U_last)
        final_policy = get_all_policies(mdp, U_last, epsilon)

        # 3a. print the table
        print(final_policy)
        # 3b. then the final R(s) > …
        p = _format_reward(last_r)
        print(f"R(s) > {p}")

    print("Reward values where policy changes occurred:")
    print(change_points)

    return change_points
