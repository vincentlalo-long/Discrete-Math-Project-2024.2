import tensorflow as tf
import numpy as np
from UAV_env import UAVEnv
import time
import matplotlib.pyplot as plt
from state_normalization import StateNormalization
import os
#####################  Hyper Parameters  ####################
MAX_EPISODES = 1000
LR_A = 0.001
LR_C = 0.002
GAMMA = 0.001
TAU = 0.01
VAR_MIN = 0.01
MEMORY_CAPACITY = 10000
BATCH_SIZE = 64
OUTPUT_GRAPH = False
DELAY_ACTOR_UPDATE = 2

###############################  TD3 AGENT  ####################################
class TD3:
    def __init__(self, a_dim, s_dim, a_bound):
        self.memory = np.zeros((MEMORY_CAPACITY, s_dim * 2 + a_dim + 1), dtype=np.float32)
        self.pointer = 0
        self.learn_step = 0
        self.sess = tf.Session()

        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound
        self.S = tf.placeholder(tf.float32, [None, s_dim], 's')
        self.S_ = tf.placeholder(tf.float32, [None, s_dim], 's_')
        self.R = tf.placeholder(tf.float32, [None, 1], 'r')
        self.A = tf.placeholder(tf.float32, [None, a_dim], 'a')

        with tf.variable_scope('Actor'):
            self.a = self._build_a(self.S, scope='eval', trainable=True)
            a_ = self._build_a(self.S_, scope='target', trainable=False)

        with tf.variable_scope('Critic1'):
            q1 = self._build_c(self.S, self.A, scope='eval', trainable=True)
            q1_ = self._build_c(self.S_, a_, scope='target', trainable=False)

        with tf.variable_scope('Critic2'):
            q2 = self._build_c(self.S, self.A, scope='eval', trainable=True)
            q2_ = self._build_c(self.S_, a_, scope='target', trainable=False)

        self.ae_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/eval')
        self.at_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/target')
        self.c1e_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic1/eval')
        self.c1t_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic1/target')
        self.c2e_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic2/eval')
        self.c2t_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic2/target')

        self.soft_replace = [
            tf.assign(t, (1 - TAU) * t + TAU * e) for t, e in zip(
                self.at_params + self.c1t_params + self.c2t_params,
                self.ae_params + self.c1e_params + self.c2e_params)]

        noise = tf.clip_by_value(tf.random_normal(tf.shape(a_), stddev=0.2), -0.5, 0.5)
        a_ = tf.clip_by_value(a_ + noise, -1, 1)
        q_min = tf.minimum(q1_, q2_)
        q_target = self.R + GAMMA * q_min

        td_error1 = tf.losses.mean_squared_error(labels=q_target, predictions=q1)
        td_error2 = tf.losses.mean_squared_error(labels=q_target, predictions=q2)

        self.c1_train = tf.train.AdamOptimizer(LR_C).minimize(td_error1, var_list=self.c1e_params)
        self.c2_train = tf.train.AdamOptimizer(LR_C).minimize(td_error2, var_list=self.c2e_params)

        q_for_actor = self._build_c(self.S, self.a, scope='Critic1/eval', trainable=True, reuse=True)
        a_loss = -tf.reduce_mean(q_for_actor)
        self.a_train = tf.train.AdamOptimizer(LR_A).minimize(a_loss, var_list=self.ae_params)

        self.sess.run(tf.global_variables_initializer())

    def choose_action(self, s):
        return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]

    def learn(self):
        indices = np.random.choice(MEMORY_CAPACITY, size=BATCH_SIZE)
        bt = self.memory[indices, :]
        bs = bt[:, :self.s_dim]
        ba = bt[:, self.s_dim: self.s_dim + self.a_dim]
        br = bt[:, -self.s_dim - 1: -self.s_dim]
        bs_ = bt[:, -self.s_dim:]

        self.sess.run([self.c1_train, self.c2_train], {self.S: bs, self.A: ba, self.R: br, self.S_: bs_})

        if self.learn_step % DELAY_ACTOR_UPDATE == 0:
            self.sess.run(self.a_train, {self.S: bs})
            self.sess.run(self.soft_replace)

        self.learn_step += 1

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, a, [r], s_))
        index = self.pointer % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.pointer += 1

    def _build_a(self, s, scope, trainable):
        with tf.variable_scope(scope):
            net = tf.layers.dense(s, 400, activation=tf.nn.relu6, name='l1', trainable=trainable)
            net = tf.layers.dense(net, 300, activation=tf.nn.relu6, name='l2', trainable=trainable)
            a = tf.layers.dense(net, self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)
            return tf.multiply(a, self.a_bound[1], name='scaled_a')

    def _build_c(self, s, a, scope, trainable, reuse=False):
        with tf.variable_scope(scope, reuse=reuse):
            n_l1 = 400
            w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
            w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
            b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)
            net = tf.nn.relu6(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
            net = tf.layers.dense(net, 300, activation=tf.nn.relu6, name='l2', trainable=trainable)
            return tf.layers.dense(net, 1, trainable=trainable)

###############################  Training  ####################################
np.random.seed(1)
tf.set_random_seed(1)

env = UAVEnv()
MAX_EP_STEPS = env.slot_num
s_dim = env.state_dim
a_dim = env.action_dim
a_bound = env.action_bound

td3 = TD3(a_dim, s_dim, a_bound)
s_normal = StateNormalization()

var = 0.3  

ep_reward_list = []
t1 = time.time()

for i in range(MAX_EPISODES):
    s = env.reset()
    ep_reward = 0
    j = 0
    while j < MAX_EP_STEPS:
        a = td3.choose_action(s_normal.state_normal(s))
        a = np.clip(np.random.normal(a, var), *a_bound)
        s_, r, is_terminal, step_redo, offloading_ratio_change, reset_dist = env.step(a)

        if step_redo:
            continue
        if reset_dist:
            a[2] = -1
        if offloading_ratio_change:
            a[3] = -1

        td3.store_transition(s_normal.state_normal(s), a, r, s_normal.state_normal(s_))

        if td3.pointer > MEMORY_CAPACITY:
            var = max(var * 0.9995, VAR_MIN)
            td3.learn()

        s = s_
        ep_reward += r
        if j == MAX_EP_STEPS - 1 or is_terminal:
            print('Episode:', i, ' Steps: %2d' % j, ' Reward: %7.2f' % ep_reward, 'Explore: %.3f' % var)
            ep_reward_list = np.append(ep_reward_list, ep_reward)
            with open('output.txt', 'a') as file_obj:
                file_obj.write("\n======== This episode is done ========")
            break
        j += 1

print('Running time: ', time.time() - t1)
plt.plot(ep_reward_list)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.show()
import pandas as pd


df = pd.DataFrame({
    'Episode': np.arange(len(ep_reward_list)),
    'Reward': ep_reward_list
})
save_path = '/python_project/episode_rewards_td3.csv'
df.to_csv(save_path, index=False)
print("Saved episode rewards to episode_rewards_td3.csv")