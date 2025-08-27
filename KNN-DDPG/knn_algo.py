# KNN-DDPG with PER and Decay LR for UAV-MEC

import tensorflow as tf
import numpy as np
from UAV_env import UAVEnv
import time
import matplotlib.pyplot as plt
from state_normalization import StateNormalization
from collections import defaultdict
from sklearn.neighbors import KNeighborsClassifier

#####################  Hyperparameters  ####################
MAX_EPISODES = 1000
LR_A = 0.001
LR_C = 0.002
GAMMA = 0.001
TAU = 0.01
VAR_MIN = 0.01
MEMORY_CAPACITY = 10000
BATCH_SIZE = 64
OUTPUT_GRAPH = False

KNN_K = 3
COUNT_DECAY = 0.99
COUNT_WEIGHT = 0.1

#####################  KNN Count-Based Reward Module  ####################
class CountRewardModule:
    def __init__(self):
        self.counts = defaultdict(int)
        self.knn_model = KNeighborsClassifier(n_neighbors=KNN_K)
        self.state_buffer = []
        self.class_buffer = []
        self.class_id = 0

    def update_and_get_bonus(self, state, episode):
        flat_state = state.flatten()
        if len(self.state_buffer) >= KNN_K:
            label = self.knn_model.predict([flat_state])[0]
        else:
            label = self.class_id
            self.class_id += 1

        self.counts[label] += 1
        self.state_buffer.append(flat_state)
        self.class_buffer.append(label)

        if len(self.state_buffer) >= KNN_K:
            self.knn_model.fit(self.state_buffer, self.class_buffer)

        d_count = self.counts[label]
        beta = COUNT_WEIGHT * (COUNT_DECAY ** episode)
        bonus = beta / (d_count + 1e-5)
        return bonus

#####################  DDPG Core Class with PER and LR decay  ####################
class DDPG(object):
    def __init__(self, a_dim, s_dim, a_bound):
        self.memory = []
        self.priorities = []
        self.pointer = 0
        self.sess = tf.Session()

        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound
        self.S = tf.placeholder(tf.float32, [None, s_dim], 's')
        self.S_ = tf.placeholder(tf.float32, [None, s_dim], 's_')
        self.R = tf.placeholder(tf.float32, [None, 1], 'r')
        self.lr_a = tf.placeholder(tf.float32, None, name="lr_a")
        self.lr_c = tf.placeholder(tf.float32, None, name="lr_c")

        with tf.variable_scope('Actor'):
            self.a = self._build_a(self.S, scope='eval', trainable=True)
            a_ = self._build_a(self.S_, scope='target', trainable=False)

        with tf.variable_scope('Critic'):
            q = self._build_c(self.S, self.a, scope='eval', trainable=True)
            q_ = self._build_c(self.S_, a_, scope='target', trainable=False)

        self.ae_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/eval')
        self.at_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/target')
        self.ce_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic/eval')
        self.ct_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic/target')

        self.soft_replace = [tf.assign(t, (1 - TAU) * t + TAU * e)
                             for t, e in zip(self.at_params + self.ct_params, self.ae_params + self.ce_params)]

        q_target = self.R + GAMMA * q_
        td_error = tf.losses.mean_squared_error(labels=q_target, predictions=q)
        a_loss = -tf.reduce_mean(q)

        self.ctrain = tf.train.AdamOptimizer(self.lr_c).minimize(td_error, var_list=self.ce_params)
        self.atrain = tf.train.AdamOptimizer(self.lr_a).minimize(a_loss, var_list=self.ae_params)

        self.sess.run(tf.global_variables_initializer())
        if OUTPUT_GRAPH:
            tf.summary.FileWriter("logs/", self.sess.graph)

    def choose_action(self, s):
        return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]

    def learn(self):
        self.sess.run(self.soft_replace)

        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()
        indices = np.random.choice(len(self.memory), size=BATCH_SIZE, p=probs)

        batch = [self.memory[i] for i in indices]
        bs = np.vstack([b[0] for b in batch])
        ba = np.vstack([b[1] for b in batch])
        br = np.vstack([[b[2]] for b in batch])
        bs_ = np.vstack([b[3] for b in batch])

        lr_a = LR_A * (0.995 ** (self.pointer // 1000))
        lr_c = LR_C * (0.995 ** (self.pointer // 1000))

        self.sess.run(self.atrain, {self.S: bs, self.lr_a: lr_a})
        self.sess.run(self.ctrain, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_, self.lr_c: lr_c})

        td_errors = br.flatten()
        for i, idx in enumerate(indices):
            self.priorities[idx] = abs(td_errors[i]) + 1e-5

    def store_transition(self, s, a, r, s_):
        transition = (s, a, r, s_)
        td_error = abs(r)
        if len(self.memory) < MEMORY_CAPACITY:
            self.memory.append(transition)
            self.priorities.append(td_error)
        else:
            idx = self.pointer % MEMORY_CAPACITY
            self.memory[idx] = transition
            self.priorities[idx] = td_error
        self.pointer += 1

    def _build_a(self, s, scope, trainable):
        with tf.variable_scope(scope):
            net = tf.layers.dense(s, 400, activation=tf.nn.relu6, name='l1', trainable=trainable)
            net = tf.layers.dense(net, 300, activation=tf.nn.relu6, name='l2', trainable=trainable)
            net = tf.layers.dense(net, 10, activation=tf.nn.relu, name='l3', trainable=trainable)
            a = tf.layers.dense(net, self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)
            return tf.multiply(a, self.a_bound[1], name='scaled_a')

    def _build_c(self, s, a, scope, trainable):
        with tf.variable_scope(scope):
            n_l1 = 400
            w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
            w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
            b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)
            net = tf.nn.relu6(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
            net = tf.layers.dense(net, 300, activation=tf.nn.relu6, name='l2', trainable=trainable)
            net = tf.layers.dense(net, 10, activation=tf.nn.relu, name='l3', trainable=trainable)
            return tf.layers.dense(net, 1, trainable=trainable)

#####################  Training Loop  ####################
np.random.seed(1)
tf.set_random_seed(1)

env = UAVEnv()
MAX_EP_STEPS = env.slot_num
s_dim = env.state_dim
a_dim = env.action_dim
a_bound = env.action_bound

count_reward_module = CountRewardModule()
ddpg = DDPG(a_dim, s_dim, a_bound)
s_normal = StateNormalization()

var = 0.01
t1 = time.time()
ep_reward_list = []

for i in range(MAX_EPISODES):
    s = env.reset()
    ep_reward = 0
    j = 0
    while j < MAX_EP_STEPS:
        a = ddpg.choose_action(s_normal.state_normal(s))
        a = np.clip(np.random.normal(a, var), *a_bound)
        s_, r, is_terminal, step_redo, offloading_ratio_change, reset_dist = env.step(a)
        if step_redo:
            continue
        if reset_dist:
            a[2] = -1
        if offloading_ratio_change:
            a[3] = -1

        r_bonus = count_reward_module.update_and_get_bonus(s_normal.state_normal(s_), i)

        # = 5.0
        #start_episode = 600
        #warmup_span = 100
        #penalty = max_penalty * min(1.0, (i - start_episode) / warmup_span) if i >= start_episode else 0.0

        r_total = r + r_bonus 
        ddpg.store_transition(s_normal.state_normal(s), a, r_total, s_normal.state_normal(s_))

        if ddpg.pointer > BATCH_SIZE:
            ddpg.learn()

        s = s_
        ep_reward += r
        if j == MAX_EP_STEPS - 1 or is_terminal:
            print('Episode:', i, ' Steps: %2d' % j, ' Reward: %7.2f' % ep_reward, 'Explore: %.3f' % var)
            ep_reward_list = np.append(ep_reward_list, ep_reward)
            break
        j += 1

print('Running time: ', time.time() - t1)
plt.plot(ep_reward_list)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.show()

import pandas as pd
df = pd.DataFrame({'Episode': np.arange(len(ep_reward_list)), 'Reward': ep_reward_list})
df.to_csv('episode_rewards_knn.csv', index=False)