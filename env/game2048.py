import numpy as np
import random

NUM_ACTIONS = 4
STATE_CHANNELS = 16  # channel i => tile 2**i (0 = empty)


class Game2048:
    def __init__(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.spawn_tile()
        self.spawn_tile()

    def seed(self, seed_value: int):
        random.seed(seed_value)
        np.random.seed(seed_value)

    def compress_left(self, row):
        non_zero = row[row != 0]
        return np.concatenate([
            non_zero,
            np.zeros(len(row) - len(non_zero), dtype=np.int32),
        ])

    def merge(self, row):
        reward = 0.0
        i = 0

        while i < len(row) - 1:
            if row[i] != 0 and row[i] == row[i + 1]:
                row[i] *= 2
                reward += np.log2(row[i]) / 4.0
                row[i + 1] = 0
                i += 2
            else:
                i += 1

        return row, reward

    def move_left(self):
        total_reward = 0.0
        new_board = self.board.copy()

        for i in range(4):
            row = self.compress_left(new_board[i])
            row, r = self.merge(row)
            row = self.compress_left(row)
            new_board[i] = row
            total_reward += r

        self.board = new_board
        return total_reward

    def move_right(self):
        total_reward = 0.0
        new_board = self.board.copy()

        for i in range(4):
            row = new_board[i][::-1]
            row = self.compress_left(row)
            row, r = self.merge(row)
            row = self.compress_left(row)
            new_board[i] = row[::-1]
            total_reward += r

        self.board = new_board
        return total_reward

    def move_up(self):
        self.board = self.board.T.copy()
        reward = self.move_left()
        self.board = self.board.T.copy()
        return reward

    def move_down(self):
        self.board = self.board.T.copy()
        reward = self.move_right()
        self.board = self.board.T.copy()
        return reward

    def _apply_move(self, action):
        if action == 0:
            return self.move_up()
        if action == 1:
            return self.move_down()
        if action == 2:
            return self.move_left()
        return self.move_right()

    def _board_after_move(self, action):
        board = self.board.copy()
        saved = self.board
        self.board = board
        old = self.board.copy()
        self._apply_move(action)
        result = self.board.copy()
        self.board = saved
        return result, not np.array_equal(old, result)

    def get_action_mask(self):
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for action in range(NUM_ACTIONS):
            _, changed = self._board_after_move(action)
            if changed:
                mask[action] = 1.0
        return mask

    def get_legal_actions(self):
        return [a for a in range(NUM_ACTIONS) if self.get_action_mask()[a] > 0]

    def spawn_tile(self):
        empty = np.argwhere(self.board == 0)
        if len(empty) == 0:
            return
        i, j = random.choice(empty)
        self.board[i, j] = 4 if random.random() < 0.1 else 2

    def get_state(self):
        state = np.zeros((STATE_CHANNELS, 4, 4), dtype=np.float32)
        for i in range(4):
            for j in range(4):
                value = self.board[i, j]
                channel = 0 if value == 0 else int(np.log2(value))
                state[channel, i, j] = 1.0
        return state

    def _shaping_reward(self, old_board, merge_reward):
        reward = merge_reward
        old_max = old_board.max()
        new_max = self.board.max()
        if new_max > old_max:
            reward += np.log2(new_max) * 0.25

        old_empty = np.count_nonzero(old_board == 0)
        new_empty = np.count_nonzero(self.board == 0)
        reward += 0.02 * (new_empty - old_empty)
        return reward

    def step(self, action):
        old_board = self.board.copy()
        old = self.board.copy()

        merge_reward = self._apply_move(action)
        changed = not np.array_equal(old, self.board)

        if not changed:
            reward = -0.1
        else:
            reward = self._shaping_reward(old_board, merge_reward)
            self.spawn_tile()

        done = not self.can_move()
        return self.get_state(), reward, done, {}

    def can_move(self):
        if np.any(self.board == 0):
            return True

        for i in range(4):
            for j in range(4):
                if i < 3 and self.board[i][j] == self.board[i + 1][j]:
                    return True
                if j < 3 and self.board[i][j] == self.board[i][j + 1]:
                    return True

        return False

    def reset(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.spawn_tile()
        self.spawn_tile()
        return self.get_state()

    def max_tile(self):
        return int(self.board.max())

    def render(self):
        print(self.board)
